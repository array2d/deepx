// def quantization/_q8_0([+]float32|[+]uint16 #values) -> ([+]uint8 #blocks)
#include <rwkernel_slot.h>
#include <math.h>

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
        float value = 0;
        memcpy((uint8_t *)&value + 4 - shape.width, source + index * shape.width, shape.width);
        if (!(fabsf(value) < 65520.0f * 127)) return -ERANGE;
    }
    uint8_t *wire = kvlangXvalueNewKey(call->space, call->destination.data, call->destination.length,
                                      call->anchor, KVSPACE_KEY_BINARY, NULL, count * 34, type);
    if (!wire) return -ENOMEM;
    uint8_t *output = wire + KVSPACE_XVALUE_HEAD_LEN;
    for (size_t block = 0; block < count; ++block, output += 34) {
        float values[32] = {0};
        float maximum = 0;
        for (unsigned index = 0; index < 32; ++index, source += shape.width) {
            memcpy((uint8_t *)&values[index] + 4 - shape.width, source, shape.width);
            maximum = fmaxf(maximum, fabsf(values[index]));
        }
        float scale = maximum / 127;
        _Float16 encoded = (_Float16)scale;
        memcpy(output, &encoded, sizeof encoded);
        float inverse = encoded == 0 ? 0 : 1 / scale;
        for (unsigned index = 0; index < 32; ++index)
            output[2 + index] = (uint8_t)(int8_t)roundf(values[index] * inverse);
    }
    return 0;
}
