file(READ "${SRC}" _HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _BYTES "${_HEX}")
string(LENGTH "${_HEX}" _HLEN)
math(EXPR _LEN "${_HLEN} / 2")
file(WRITE "${DST}"
"#ifndef GLC_UNI_METAL_SRC_H\n#define GLC_UNI_METAL_SRC_H\n#include <stddef.h>\nstatic const unsigned char GLC_UNI_METAL_MSL_SRC[] = { ${_BYTES} };\nstatic const size_t GLC_UNI_METAL_MSL_LEN = ${_LEN}u;\n#endif\n"
)
