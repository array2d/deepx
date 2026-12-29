// def gguf/_tensor([]char/utf8|[]char/utf32 #path) -> (map #tensors, map #metadata) on cpu
#include "kvlang_runtime.h"
#include <sys/mman.h>

typedef struct {
    const uint8_t *data;
    size_t remaining;
} GGUFReader;

typedef struct {
    kvspace_segment_t key;
    const void *data;
    uint64_t length;
    uint32_t type;
} GGUFField;

typedef struct {
    kvspace_segment_t key;
    const char *dtype;
    int64_t shape[4], offset, length;
    uint32_t rank;
} GGUFTensor;

static bool gguf_take(GGUFReader *reader, void *value, size_t bytes) {
    if (bytes > reader->remaining) return false;
    if (value) memcpy(value, reader->data, bytes);
    reader->data += bytes;
    reader->remaining -= bytes;
    return true;
}

static bool gguf_string(GGUFReader *reader, kvspace_segment_t *string) {
    uint64_t length;
    if (!gguf_take(reader, &length, sizeof length)) return false;
    if (string) *string = (kvspace_segment_t){reader->data, length, KVSPACE_STRING, 0};
    return gguf_take(reader, NULL, length);
}

static int gguf_field(GGUFReader *reader, GGUFField *field) {
    static const uint8_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (!gguf_string(reader, &field->key) || !field->key.length ||
        !gguf_take(reader, &field->type, sizeof field->type)) return -EBADMSG;
    uint32_t type = field->type;
    uint64_t count = 1;
    if (type == 9 && (!gguf_take(reader, &type, sizeof type) || !gguf_take(reader, &count, sizeof count)))
        return -EBADMSG;
    if (type >= sizeof widths || type == 9) return -ENOTSUP;
    if (type == 8) {
        kvspace_segment_t text;
        for (uint64_t index = 0; index < count; ++index) {
            if (!gguf_string(reader, &text)) return -EBADMSG;
            field->data = text.data;
            field->length = text.length;
        }
        return 0;
    }
    field->data = reader->data;
    field->length = widths[type];
    if (count > reader->remaining / field->length) return -EBADMSG;
    return gguf_take(reader, NULL, count * field->length) ? 0 : -EBADMSG;
}

static int gguf_descriptor(GGUFReader *reader, GGUFTensor *entry) {
    if (!gguf_string(reader, &entry->key) || !entry->key.length ||
        !gguf_take(reader, &entry->rank, sizeof entry->rank) || !entry->rank || entry->rank > 4)
        return -EBADMSG;
    int64_t elements = 1;
    for (uint32_t axis = entry->rank; axis; --axis) {
        int64_t size;
        if (!gguf_take(reader, &size, sizeof size) || size <= 0) return -EBADMSG;
        if (__builtin_mul_overflow(elements, size, &elements)) return -EOVERFLOW;
        entry->shape[axis - 1] = size;
    }
    uint32_t type;
    if (!gguf_take(reader, &type, sizeof type) || !gguf_take(reader, &entry->offset, sizeof entry->offset) ||
        entry->offset < 0) return -EBADMSG;
    int64_t width;
    switch (type) {
    case 0: entry->dtype = "F32"; width = 4; break;
    case 1: entry->dtype = "F16"; width = 2; break;
    case 8:
        if (entry->shape[entry->rank - 1] % 32) return -EBADMSG;
        entry->dtype = "Q8_0";
        elements /= 32;
        width = 34;
        break;
    case 30: entry->dtype = "BF16"; width = 2; break;
    default: return -ENOTSUP;
    }
    return __builtin_mul_overflow(elements, width, &entry->length) ? -EOVERFLOW : 0;
}

static int gguf_key_order(const void *left, const void *right) {
    const kvspace_segment_t *first = left, *second = right;
    if (first->length != second->length) return first->length < second->length ? -1 : 1;
    return memcmp(first->data, second->data, first->length);
}

static bool gguf_unique_keys(void *records, size_t count, size_t stride) {
    qsort(records, count, stride, gguf_key_order);
    const uint8_t *previous = records;
    for (size_t index = 1; index < count; ++index, previous += stride)
        if (!gguf_key_order(previous, previous + stride)) return false;
    return true;
}

static int gguf_order(const void *left, const void *right) {
    const GGUFTensor *first = left, *second = right;
    return (first->offset > second->offset) - (first->offset < second->offset);
}

static int gguf_publish(HostCall *call, GGUFField *fields, uint64_t field_count, GGUFTensor *entries, uint64_t count) {
    static const char *types[] = {"uint8", "int8", "uint16", "int16", "uint32", "int32", "float32",
                                  "bool", "[]char/utf8", NULL, "uint64", "int64", "float64"};
    kvspace_anchor_t metadata, tensors;
    void *space = call->space;
    int status = start_group(space, (HostKey){.root = call->outputs[1].binding.path}, "map", false, &metadata);
    for (uint64_t index = 0; !status && index < field_count; ++index) {
        const GGUFField *field = &fields[index];
        if (field->type == 9) continue;
        HostKey key = {.parent = &metadata, .member = field->key};
        status = store_member(space, key, field->data, field->length, types[field->type]);
    }
    if (!status) status = start_group(space, (HostKey){.root = call->outputs[0].binding.path}, "map", false, &tensors);
    for (uint64_t index = 0; !status && index < count; ++index) {
        const GGUFTensor *entry = &entries[index];
        HostKey key = {.parent = &tensors, .member = entry->key};
        kvspace_anchor_t tensor;
        char type[sizeof "[4]int64"];
        snprintf(type, sizeof type, "[%u]int64", entry->rank);
        status = start_group(space, key, "map", false, &tensor);
        if (!status) status = store_member(space, string_member(&tensor, "dtype"), entry->dtype, strlen(entry->dtype), "[]char/utf8");
        if (!status) status = store_member(space, string_member(&tensor, "offset"), &entry->offset, sizeof entry->offset, "int64");
        if (!status) status = store_member(space, string_member(&tensor, "length"), &entry->length, sizeof entry->length, "int64");
        if (!status) status = store_member(space, string_member(&tensor, "shape"), entry->shape, entry->rank * sizeof(int64_t), type);
    }
    return status;
}

static int gguf_index(HostCall *call, const uint8_t *file, int64_t size) {
    GGUFReader reader = {file, size};
    uint64_t count, field_count;
    if (!gguf_take(&reader, NULL, 8) || memcmp(file, "GGUF\x03\0\0\0", 8) ||
        !gguf_take(&reader, &count, sizeof count) || !gguf_take(&reader, &field_count, sizeof field_count) ||
        count > reader.remaining / 32 || field_count > reader.remaining / 13) return -EBADMSG;
    GGUFField *fields = calloc(field_count + 1, sizeof *fields);
    GGUFTensor *entries = calloc(count + 1, sizeof *entries);
    int status = fields && entries ? 0 : -ENOMEM;
    uint32_t alignment = 32;
    for (uint64_t index = 0; !status && index < field_count; ++index) {
        GGUFField *field = &fields[index];
        status = gguf_field(&reader, field);
        if (!status && field->key.length == 17 && !memcmp(field->key.data, "general.alignment", 17)) {
            if (field->type != 4) status = -EBADMSG;
            else memcpy(&alignment, field->data, sizeof alignment);
        }
    }
    if (!alignment || (alignment & (alignment - 1))) status = -EBADMSG;
    for (uint64_t index = 0; !status && index < count; ++index) status = gguf_descriptor(&reader, &entries[index]);
    if (!status) qsort(entries, count, sizeof *entries, gguf_order);
    int64_t base = (reader.data - file + alignment - 1) & -(int64_t)alignment;
    int64_t end = base;
    for (uint64_t index = 0; !status && index < count; ++index) {
        GGUFTensor *entry = &entries[index];
        if (entry->offset % alignment || entry->offset > size - base) { status = -EBADMSG; break; }
        entry->offset += base;
        if (entry->offset < end || entry->length > size - entry->offset) status = -EBADMSG;
        else end = entry->offset + entry->length;
    }
    if (!status && (!gguf_unique_keys(fields, field_count, sizeof *fields) ||
                    !gguf_unique_keys(entries, count, sizeof *entries))) status = -EBADMSG;
    if (!status) status = gguf_publish(call, fields, field_count, entries, count);
    free(entries);
    free(fields);
    return status;
}

static int rwkernel_gguf_tensor(HostCall *call) {
    if (!valid_c_strings(call, 1)) return -EINVAL;
    int descriptor = open(call->inputs[0].text, O_RDONLY);
    if (descriptor < 0) return -errno;
    struct stat information;
    if (fstat(descriptor, &information) || information.st_size < 24) {
        close(descriptor);
        return -EBADMSG;
    }
    uint8_t *file = mmap(NULL, information.st_size, PROT_READ, MAP_PRIVATE, descriptor, 0);
    int status = file == MAP_FAILED ? -errno : gguf_index(call, file, information.st_size);
    if (file != MAP_FAILED) munmap(file, information.st_size);
    close(descriptor);
    return status;
}
