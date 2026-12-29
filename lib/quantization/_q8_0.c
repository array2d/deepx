// def quantization/_q8_0([+]float32|[+]uint16 #values) -> ([+]uint8 #blocks) on cpu
#include <rwkernel_slot.h>
#include <math.h>

static inline float quantization_value(const uint8_t *source, bool words) {
    float value;
    if (words) {
        uint16_t word;
        memcpy(&word, source, sizeof word);
        uint32_t bits = (uint32_t)word << 16;
        memcpy(&value, &bits, sizeof value);
    } else {
        memcpy(&value, source, sizeof value);
    }
    return value;
}

static int rwkernel_quantization_q8_0(const RWKernelCall *call) {
    if (call->count != 1) return -EINVAL;
    const KVLangSlot input = call->inputs[0];
    int64_t dimensions[KVLANG_XVALUE_COMPACT_MAX_AXES];
    CompactShape shape;
    int status = compact_inspect(input, dimensions, &shape);
    if (status) return status;
    bool words = !strcmp(shape.element, "uint16");
    if (!words && strcmp(shape.element, "float32")) return -EINVAL;
    int64_t columns = dimensions[shape.rank - 1];
    if (!columns || columns % 32 || shape.rank == KVLANG_XVALUE_COMPACT_MAX_AXES) return -EINVAL;
    char type[11 * KVLANG_XVALUE_COMPACT_MAX_AXES + sizeof "[]uint8"];
    size_t used = 0;
    type[used++] = '[';
    for (unsigned axis = 0; axis + 1 < shape.rank; ++axis)
        used += snprintf(type + used, sizeof type - used, "%" PRId64 ",", dimensions[axis]);
    snprintf(type + used, sizeof type - used, "%" PRId64 ",34]uint8", columns / 32);
    if (!slot_type_matches((KVLangSlice){(const uint8_t *)call->type, strlen(call->type)},
                           (KVLangSlice){(const uint8_t *)type, strlen(type)})) return -EINVAL;
    const size_t count = shape.elements / 32;
    const uint8_t *source = input.body.data;
    for (size_t index = 0; index < shape.elements; ++index) {
        float value = quantization_value(source + index * shape.width, words);
        if (!(fabsf(value) < 65520.0f * 127)) return -ERANGE;
    }
    uint8_t *wire = kvlangXvalueNewKey(call->space, call->destination.data, call->destination.length,
                                      call->anchor, KVSPACE_KEY_BINARY, NULL, count * 34, type);
    if (!wire) return -ENOMEM;
    uint8_t *output = wire + KVSPACE_XVALUE_HEAD_LEN;
    for (size_t block = 0; block < count; ++block, output += 34) {
        float values[32];
        float maximum = 0;
        for (unsigned index = 0; index < 32; ++index) {
            values[index] = quantization_value(source + index * shape.width, words);
            float magnitude = fabsf(values[index]);
            maximum = magnitude > maximum ? magnitude : maximum;
        }
        source += 32 * shape.width;
        float scale = maximum / 127;
        _Float16 encoded = (_Float16)scale;
        memcpy(output, &encoded, sizeof encoded);
        float inverse = encoded == 0 ? 0 : 1 / scale;
        for (unsigned index = 0; index < 32; ++index) {
            float normalized = values[index] * inverse;
            int integer = (int)normalized;
            int nearest = integer + (normalized - integer >= 0.5f) - (integer - normalized >= 0.5f);
            output[2 + index] = (uint8_t)nearest;
        }
    }
    return 0;
}
