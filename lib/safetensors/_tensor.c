// def safetensors/_tensor([]char/utf8|[]char/utf32 #path) -> (map #tensors) on cpu
#include "kvlang_runtime.h"
#include <json-c/json.h>

typedef struct {
    const char *name, *dtype;
    int64_t begin, end;
    struct json_object *shape;
} SafetensorsEntry;

static int safetensors_order(const void *left, const void *right) {
    const SafetensorsEntry *first = left, *second = right;
    if (first->begin != second->begin) return first->begin < second->begin ? -1 : 1;
    return (first->end > second->end) - (first->end < second->end);
}

static int safetensors_integer(struct json_object *array, size_t index, int64_t *value) {
    struct json_object *item = json_object_array_get_idx(array, index);
    if (!json_object_is_type(item, json_type_int) || json_object_get_int64(item) < 0 ||
        json_object_get_uint64(item) > INT64_MAX) return -EBADMSG;
    *value = json_object_get_int64(item);
    return 0;
}

static int safetensors_entry(SafetensorsEntry *entry, struct json_object *description) {
    struct json_object *type, *offsets;
    if (!json_object_object_get_ex(description, "dtype", &type) || !json_object_is_type(type, json_type_string) ||
        !json_object_object_get_ex(description, "shape", &entry->shape) || !json_object_is_type(entry->shape, json_type_array) ||
        !json_object_object_get_ex(description, "data_offsets", &offsets) || !json_object_is_type(offsets, json_type_array) ||
        json_object_array_length(offsets) != 2 || safetensors_integer(offsets, 0, &entry->begin) ||
        safetensors_integer(offsets, 1, &entry->end)) return -EBADMSG;

    entry->dtype = json_object_get_string(type);
    if (strlen(entry->dtype) != (size_t)json_object_get_string_len(type)) return -EBADMSG;
    static const struct { const char *type; int width; } elements[] = {
        {"BF16", 2}, {"BOOL", 1}, {"F16", 2}, {"F32", 4}, {"F64", 8}, {"F8_E4M3", 1}, {"F8_E5M2", 1},
        {"I16", 2}, {"I32", 4}, {"I64", 8}, {"I8", 1}, {"U16", 2}, {"U32", 4}, {"U64", 8}, {"U8", 1}
    };
    int64_t bytes = 0;
    for (size_t index = 0; index < sizeof elements / sizeof *elements; ++index)
        if (!strcmp(entry->dtype, elements[index].type)) bytes = elements[index].width;
    if (!bytes) return -ENOTSUP;
    size_t rank = json_object_array_length(entry->shape);
    if (rank > KVLANG_XVALUE_COMPACT_MAX_AXES) return -EOVERFLOW;
    for (size_t axis = 0; axis < rank; ++axis) {
        int64_t size;
        if (safetensors_integer(entry->shape, axis, &size)) return -EBADMSG;
        if (__builtin_mul_overflow(bytes, size, &bytes)) return -EOVERFLOW;
    }
    return entry->end - entry->begin == bytes ? 0 : -EBADMSG;
}

static size_t safetensors_fields(const char *header, size_t length) {
    size_t count = 0;
    bool quoted = false;
    for (size_t index = 0; index < length; ++index) {
        if (header[index] == '"') quoted = !quoted;
        else if (quoted && header[index] == '\\') ++index;
        else if (!quoted && header[index] == ':') ++count;
    }
    return count;
}

static int safetensors_publish(HostCall *call, struct json_object *header, size_t fields, int64_t base, int64_t bytes) {
    if (!json_object_is_type(header, json_type_object)) return -EBADMSG;
    SafetensorsEntry *entries = calloc((size_t)json_object_object_length(header) + 1, sizeof *entries);
    if (!entries) return -ENOMEM;
    size_t count = 0;
    int status = 0;
    size_t members = json_object_object_length(header);
    json_object_object_foreach(header, name, description) {
        if (!*name || !json_object_is_type(description, json_type_object)) { status = -EBADMSG; break; }
        members += json_object_object_length(description);
        if (!strcmp(name, "__metadata__")) continue;
        entries[count].name = name;
        status = safetensors_entry(&entries[count], description);
        if (status) break;
        ++count;
    }
    if (!status && members != fields) status = -EBADMSG;
    if (!status) qsort(entries, count, sizeof *entries, safetensors_order);
    int64_t position = 0;
    for (size_t index = 0; !status && index < count; ++index) {
        if (entries[index].begin != position) status = -EBADMSG;
        position = entries[index].end;
    }
    if (!status && position != bytes) status = -EBADMSG;

    kvspace_anchor_t tensors;
    void *space = call->space;
    if (!status) status = start_group(space, (HostKey){.root = call->outputs[0].binding.path}, "map", false, &tensors);
    for (size_t index = 0; !status && index < count; ++index) {
        const SafetensorsEntry *entry = &entries[index];
        int64_t offset = base + entry->begin, length = entry->end - entry->begin;
        int64_t shape[KVLANG_XVALUE_COMPACT_MAX_AXES];
        size_t rank = json_object_array_length(entry->shape);
        for (size_t axis = 0; axis < rank; ++axis)
            shape[axis] = json_object_get_int64(json_object_array_get_idx(entry->shape, axis));
        char type[sizeof "[64]int64"];
        snprintf(type, sizeof type, "[%zu]int64", rank);
        kvspace_anchor_t tensor;
        status = start_group(space, string_member(&tensors, entry->name), "map", false, &tensor);
        if (!status) status = store_member(space, string_member(&tensor, "dtype"), entry->dtype, strlen(entry->dtype), "[]char/utf8");
        if (!status) status = store_member(space, string_member(&tensor, "offset"), &offset, sizeof offset, "int64");
        if (!status) status = store_member(space, string_member(&tensor, "length"), &length, sizeof length, "int64");
        if (!status) status = store_member(space, string_member(&tensor, "shape"), shape, rank * sizeof *shape, type);
    }
    free(entries);
    return status;
}

static int rwkernel_safetensors_tensor(HostCall *call) {
    if (!valid_c_strings(call, 1)) return -EINVAL;
    FILE *file = fopen(call->inputs[0].text, "rb");
    if (!file) return -errno;
    struct stat information;
    uint64_t length;
    if (fstat(fileno(file), &information) || fread(&length, sizeof length, 1, file) != 1 ||
        !length || length > 100000000 || length + 8 > (uint64_t)information.st_size) {
        fclose(file);
        return -EBADMSG;
    }
    char *data = malloc(length);
    struct json_tokener *parser = json_tokener_new();
    int status = -ENOMEM;
    if (data && parser) {
        status = -EBADMSG;
        if (fread(data, 1, length, file) == length && data[0] == '{') {
            json_tokener_set_flags(parser, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
            struct json_object *header = json_tokener_parse_ex(parser, data, (int)length);
            if (json_tokener_get_error(parser) == json_tokener_success && json_tokener_get_parse_end(parser) == length)
                status = safetensors_publish(call, header, safetensors_fields(data, length), 8 + length, information.st_size - 8 - length);
            json_object_put(header);
        }
    }
    if (parser) json_tokener_free(parser);
    free(data);
    fclose(file);
    return status;
}
