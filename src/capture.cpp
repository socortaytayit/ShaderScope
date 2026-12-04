// ShaderScope — window to PNG via PrintWindow + WIC.
#include "capture.h"

#include <wincodec.h>

#include <vector>

#include "comptr.h"

namespace ss {

bool SaveWindowPng(HWND hwnd, const std::wstring& path) {
    RECT rc{};
    if (!GetWindowRect(hwnd, &rc)) {
        return false;
    }
    const int w = rc.right - rc.left;
    const int h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) {
        return false;
    }
    HDC screen = GetDC(nullptr);
    HDC mem = CreateCompatibleDC(screen);
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof bi.bmiHeader;
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h; // top-down
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HBITMAP bmp = CreateDIBSection(screen, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    bool ok = false;
    if (bmp != nullptr) {
        HGDIOBJ old = SelectObject(mem, bmp);
        constexpr UINT kRenderFullContent = 0x00000002; // PW_RENDERFULLCONTENT
        ok = PrintWindow(hwnd, mem, kRenderFullContent) != FALSE;
        SelectObject(mem, old);
    }
    if (ok) {
        // PrintWindow leaves alpha undefined; make every pixel opaque.
        auto* px = static_cast<unsigned char*>(bits);
        for (int i = 0; i < w * h; ++i) {
            px[i * 4 + 3] = 255;
        }
        ok = false;
        ComPtr<IWICImagingFactory> wic;
        ComPtr<IWICStream> stream;
        ComPtr<IWICBitmapEncoder> enc;
        ComPtr<IWICBitmapFrameEncode> frame;
        if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                       IID_IWICImagingFactory, wic.PutVoid())) &&
            SUCCEEDED(wic->CreateStream(stream.Put())) &&
            SUCCEEDED(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) &&
            SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, enc.Put())) &&
            SUCCEEDED(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache)) &&
            SUCCEEDED(enc->CreateNewFrame(frame.Put(), nullptr)) && SUCCEEDED(frame->Initialize(nullptr)) &&
            SUCCEEDED(frame->SetSize(static_cast<UINT>(w), static_cast<UINT>(h)))) {
            WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
            ok = SUCCEEDED(frame->SetPixelFormat(&fmt)) &&
                 SUCCEEDED(frame->WritePixels(static_cast<UINT>(h), static_cast<UINT>(w) * 4,
                                              static_cast<UINT>(w) * 4 * static_cast<UINT>(h),
                                              static_cast<BYTE*>(bits))) &&
                 SUCCEEDED(frame->Commit()) && SUCCEEDED(enc->Commit());
        }
    }
    if (bmp != nullptr) {
        DeleteObject(bmp);
    }
    DeleteDC(mem);
    ReleaseDC(nullptr, screen);
    return ok;
}

} // namespace ss
