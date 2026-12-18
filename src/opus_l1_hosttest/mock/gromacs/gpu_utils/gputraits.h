#pragma once
#include "cuda_mock.h"
using DeviceFloat3 = float3;
template<typename T> using DeviceGlobalPtr = T*;
#define GMX_DEVICE_FUNC_ATTRIBUTE
