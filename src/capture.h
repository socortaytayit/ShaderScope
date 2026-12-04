// ShaderScope — save a window's client area as PNG (WIC), used by --capture.
#pragma once

#include <windows.h>

#include <string>

namespace ss {

bool SaveWindowPng(HWND hwnd, const std::wstring& path);

} // namespace ss
