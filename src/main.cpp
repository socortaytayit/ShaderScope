// ShaderScope — GPU and DirectX feature inspector + GPU benchmarks. ISO C++20.
//
// "Dashboard cards" UI drawn with Direct2D/DirectWrite. Bundles the DirectX 12 Agility SDK
// runtime (.\D3D12\D3D12Core.dll) so it reports the newest shader models (6.10+), and
// DirectML (.\DirectML.dll) for the tensor / neural benchmark.
//
// Command line:
//   ShaderScope.exe                        open the window
//   ShaderScope.exe --report <file>        write a text report of every GPU and exit
//   ShaderScope.exe --benchmark <file>     run the benchmarks on every GPU, write results, exit
//   ShaderScope.exe --capture <folder>     save a PNG of every tab and exit
//   --gpu <n>                              start on adapter n (0 = first)
//   --include-software                     also list the WARP software adapter
//   --with-benchmark                       with --capture: run the benchmark first

#include <windows.h>
#include <windowsx.h>
#include <commdlg.h>
#include <d2d1.h>
#include <dwmapi.h>
#include <dwrite.h>
#include <objbase.h>
#include <shellapi.h>
#include <wincodec.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bench.h"
#include "gpu_info.h"
#include "nvml.h"
#include "sensors.h"
#include "version.h"
#include "watch.h"

// ---------------------------------------------------------------------------------------
// Agility SDK opt-in: the D3D12 loader reads these exports from the .exe.
// ---------------------------------------------------------------------------------------
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = 621;
__declspec(dllexport) extern const char* const D3D12SDKPath = ".\\D3D12\\";
}

namespace {

using ss::AdapterInfo;
using ss::Page;

// Interface IDs for Direct2D / DirectWrite (the Windows SDK declares them with
// __declspec(uuid) only, so name them here for any compiler).
constexpr IID kIID_ID2D1Factory = {0x06152247, 0x6f50, 0x465a, {0x92, 0x45, 0x11, 0x8b, 0xfd, 0x3b, 0x60, 0x07}};
constexpr IID kIID_IDWriteFactory = {0xb859ee5a, 0xd838, 0x4b5b, {0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48}};

// ---------------------------------------------------------------------------------------
// Theme ("Dashboard cards")
// ---------------------------------------------------------------------------------------
constexpr D2D1_COLOR_F Rgb(unsigned rgb, float a = 1.0f) {
    return D2D1_COLOR_F{static_cast<float>((rgb >> 16) & 0xFF) / 255.0f,
                        static_cast<float>((rgb >> 8) & 0xFF) / 255.0f,
                        static_cast<float>(rgb & 0xFF) / 255.0f, a};
}
constexpr D2D1_COLOR_F kBg = Rgb(0x0C0E13);
constexpr D2D1_COLOR_F kCard = Rgb(0x141821);
constexpr D2D1_COLOR_F kCardInner = Rgb(0x10141B);
constexpr D2D1_COLOR_F kBorder = Rgb(0x262B36);
constexpr D2D1_COLOR_F kDivider = Rgb(0x1D2230);
constexpr D2D1_COLOR_F kText = Rgb(0xE8ECF2);
constexpr D2D1_COLOR_F kMuted = Rgb(0x8B93A3);
constexpr D2D1_COLOR_F kTrack = Rgb(0x23272F);
constexpr D2D1_COLOR_F kGoodBg = Rgb(0x1F3313);
constexpr D2D1_COLOR_F kGoodFg = Rgb(0x9BE15D);
constexpr D2D1_COLOR_F kBadBg = Rgb(0x3A1A17);
constexpr D2D1_COLOR_F kBadFg = Rgb(0xFF8A7A);
constexpr D2D1_COLOR_F kInfoBg = Rgb(0x10293A);
constexpr D2D1_COLOR_F kInfoFg = Rgb(0x7FD0FF);
constexpr D2D1_COLOR_F kPurpleBg = Rgb(0x2A2340);
constexpr D2D1_COLOR_F kPurpleFg = Rgb(0xC3B2FF);
constexpr D2D1_COLOR_F kOrangeBg = Rgb(0x3A2A10);
constexpr D2D1_COLOR_F kOrangeFg = Rgb(0xF5B544);
constexpr D2D1_COLOR_F kBlue = Rgb(0x3DB8FF);
constexpr D2D1_COLOR_F kGreen = Rgb(0x76B900);
constexpr D2D1_COLOR_F kOrange = Rgb(0xF5A524);
constexpr D2D1_COLOR_F kPurple = Rgb(0xA78BFA);
constexpr D2D1_COLOR_F kHover = Rgb(0x1B2030);
constexpr D2D1_COLOR_F kWhite = Rgb(0xFFFFFF);

D2D1_COLOR_F VendorColor(unsigned vendor) {
    switch (vendor) {
    case 0x10DE: return Rgb(0x76B900);
    case 0x1002:
    case 0x1022: return Rgb(0xED1C24);
    case 0x8086: return Rgb(0x0071C5);
    default: return Rgb(0x7A8494);
    }
}

enum class Tone { Neutral, Good, Bad, Muted };

Tone Classify(const std::string& v) {
    const auto starts = [&](const char* p) { return v.rfind(p, 0) == 0; };
    if (v == "Yes" || v == "Enabled" || v == "On" || starts("Supported") || starts("Tier ") || starts("Up to") ||
        starts("DirectX 12 Ultimate")) {
        return Tone::Good;
    }
    if (v == "No" || v == "Not supported" || v == "Disabled" || starts("No - ")) {
        return Tone::Bad;
    }
    if (v == "Not reported" || v == "None reported") {
        return Tone::Muted;
    }
    return Tone::Neutral;
}

// ---------------------------------------------------------------------------------------
// Direct2D / DirectWrite
// ---------------------------------------------------------------------------------------
enum Font { F11, F11B, F11W, F12, F12B, F12W, F13B, F18B, F22B, F26B, kFontCount };

struct Gfx {
    ss::ComPtr<ID2D1Factory> d2d;
    ss::ComPtr<IDWriteFactory> dw;
    ss::ComPtr<IDWriteTextFormat> fonts[kFontCount];

    bool Init() {
        if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, kIID_ID2D1Factory, nullptr, d2d.PutVoid())) ||
            FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, kIID_IDWriteFactory,
                                       reinterpret_cast<IUnknown**>(dw.PutVoid())))) {
            return false;
        }
        struct Spec {
            float size;
            DWRITE_FONT_WEIGHT weight;
            bool wrap;
        };
        const Spec specs[kFontCount] = {
            {11.0f, DWRITE_FONT_WEIGHT_NORMAL, false}, {11.0f, DWRITE_FONT_WEIGHT_BOLD, false},
            {11.0f, DWRITE_FONT_WEIGHT_NORMAL, true},  {12.5f, DWRITE_FONT_WEIGHT_NORMAL, false}, {12.5f, DWRITE_FONT_WEIGHT_SEMI_BOLD, false},
            {12.5f, DWRITE_FONT_WEIGHT_NORMAL, true},  {13.5f, DWRITE_FONT_WEIGHT_BOLD, false},
            {18.0f, DWRITE_FONT_WEIGHT_BOLD, false},   {22.0f, DWRITE_FONT_WEIGHT_BOLD, false},
            {26.0f, DWRITE_FONT_WEIGHT_EXTRA_BOLD, false},
        };
        for (int i = 0; i < kFontCount; ++i) {
            if (FAILED(dw->CreateTextFormat(L"Segoe UI", nullptr, specs[i].weight, DWRITE_FONT_STYLE_NORMAL,
                                            DWRITE_FONT_STRETCH_NORMAL, specs[i].size, L"en-us", fonts[i].Put()))) {
                return false;
            }
            fonts[i]->SetWordWrapping(specs[i].wrap ? DWRITE_WORD_WRAPPING_WRAP : DWRITE_WORD_WRAPPING_NO_WRAP);
            fonts[i]->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
            if (!specs[i].wrap) {
                DWRITE_TRIMMING trim{DWRITE_TRIMMING_GRANULARITY_CHARACTER, 0, 0};
                ss::ComPtr<IDWriteInlineObject> sign;
                dw->CreateEllipsisTrimmingSign(fonts[i].Get(), sign.Put());
                fonts[i]->SetTrimming(&trim, sign.Get());
            }
        }
        return true;
    }
};

Gfx g_gfx;

struct Hit {
    int id;
    D2D1_RECT_F rect;
};

// Immediate-mode painter. With rt == nullptr it only measures (layout pass).
class Painter {
public:
    explicit Painter(ID2D1RenderTarget* rt) : rt_(rt) {
        if (rt_ != nullptr) {
            rt_->CreateSolidColorBrush(kText, brush_.Put());
        }
    }
    bool Drawing() const { return rt_ != nullptr; }
    ID2D1RenderTarget* Target() const { return rt_; }

    D2D1_SIZE_F Measure(const std::wstring& text, Font f, float maxW = 10000.0f) const {
        ss::ComPtr<IDWriteTextLayout> layout;
        if (FAILED(g_gfx.dw->CreateTextLayout(text.c_str(), static_cast<UINT32>(text.size()), g_gfx.fonts[f].Get(),
                                              maxW, 10000.0f, layout.Put()))) {
            return {0, 0};
        }
        DWRITE_TEXT_METRICS m{};
        layout->GetMetrics(&m);
        return {m.widthIncludingTrailingWhitespace, m.height};
    }
    void Text(const std::wstring& text, Font f, D2D1_RECT_F r, D2D1_COLOR_F c,
              DWRITE_TEXT_ALIGNMENT align = DWRITE_TEXT_ALIGNMENT_LEADING) {
        if (!Drawing()) {
            return;
        }
        g_gfx.fonts[f]->SetTextAlignment(align);
        brush_->SetColor(c);
        rt_->DrawTextW(text.c_str(), static_cast<UINT32>(text.size()), g_gfx.fonts[f].Get(), r, brush_.Get(),
                       D2D1_DRAW_TEXT_OPTIONS_CLIP);
        g_gfx.fonts[f]->SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING);
    }
    void Fill(D2D1_RECT_F r, D2D1_COLOR_F c, float radius = 0) {
        if (!Drawing()) {
            return;
        }
        brush_->SetColor(c);
        if (radius > 0) {
            rt_->FillRoundedRectangle(D2D1::RoundedRect(r, radius, radius), brush_.Get());
        } else {
            rt_->FillRectangle(r, brush_.Get());
        }
    }
    void Stroke(D2D1_RECT_F r, D2D1_COLOR_F c, float radius = 0, float width = 1.0f) {
        if (!Drawing()) {
            return;
        }
        brush_->SetColor(c);
        const D2D1_RECT_F in{r.left + 0.5f, r.top + 0.5f, r.right - 0.5f, r.bottom - 0.5f};
        if (radius > 0) {
            rt_->DrawRoundedRectangle(D2D1::RoundedRect(in, radius, radius), brush_.Get(), width);
        } else {
            rt_->DrawRectangle(in, brush_.Get(), width);
        }
    }
    void Circle(float cx, float cy, float r, D2D1_COLOR_F c) {
        if (Drawing()) {
            brush_->SetColor(c);
            rt_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(cx, cy), r, r), brush_.Get());
        }
    }
    void Line(float x0, float y0, float x1, float y1, D2D1_COLOR_F c, float w) {
        if (Drawing()) {
            brush_->SetColor(c);
            rt_->DrawLine(D2D1::Point2F(x0, y0), D2D1::Point2F(x1, y1), brush_.Get(), w);
        }
    }
    void Card(D2D1_RECT_F r, float radius = 12.0f) {
        Fill(r, kCard, radius);
        Stroke(r, kBorder, radius);
    }

private:
    ID2D1RenderTarget* rt_ = nullptr;
    ss::ComPtr<ID2D1SolidColorBrush> brush_;
};

std::wstring W(const std::string& s) { return ss::Widen(s); }

D2D1_RECT_F Rect(float x, float y, float w, float h) { return D2D1::RectF(x, y, x + w, y + h); }

bool Inside(const D2D1_RECT_F& r, float x, float y) {
    return x >= r.left && x < r.right && y >= r.top && y < r.bottom;
}

// ---------------------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------------------
enum HitId {
    kHitNone = 0,
    kHitGpu = 1,
    kHitSave = 2,
    kHitRefresh = 3,
    kHitClose = 4,
    kHitRunBench = 5,
    kHitThumb = 6,
    kHitSaveBench = 7,
    kHitWatchGalaxy = 8,
    kHitWatchNeural = 9,
    kHitWatchLast = 15, // kHitWatchGalaxy + scene index, 8 scenes
    kHitTab0 = 100,
};

enum class TabKind { Page, Sensors, Benchmark };

struct Tab {
    std::string label;
    TabKind kind;
    int page;
};

struct SensorStats {
    double min = 0;
    double max = 0;
    bool seen = false;
};

struct BenchState {
    std::mutex lock;
    bool running = false;
    std::string stage;
    int percent = 0;
    std::vector<ss::BenchResult> results;
    bool saved = false; // current results already appended to the history file
    double powerLimitW = 0; // board power limit of the GPU the results came from (NVML)
    std::atomic<bool> cancel{false};
    std::thread worker;
};

constexpr UINT WM_BENCH_UPDATE = WM_APP + 1;
constexpr UINT_PTR kSensorTimer = 1;
constexpr float kFooterH = 56.0f;
constexpr float kPad = 16.0f;

struct App {
    HINSTANCE inst = nullptr;
    HWND wnd = nullptr;
    ss::ComPtr<ID2D1HwndRenderTarget> rt;
    UINT dpi = 96;

    std::vector<AdapterInfo> adapters;
    int current = 0;
    std::vector<Page> pages;
    std::vector<Tab> tabs;
    int tab = 0;
    std::unique_ptr<ss::Sensors> sensors;
    std::map<std::string, SensorStats> stats;
    std::vector<ss::SensorValue> lastSensors;
    bool sensorsSampled = false;

    float scrollY = 0;
    float contentH = 0;
    float viewTop = 0;
    float viewH = 0;
    std::vector<Hit> hits;
    int hover = kHitNone;
    bool dragging = false;
    float dragStartY = 0;
    float dragStartScroll = 0;

    BenchState bench;
};

App g_app;

const AdapterInfo* CurrentAdapter() {
    return g_app.adapters.empty() ? nullptr : &g_app.adapters[static_cast<std::size_t>(g_app.current)];
}

std::string FindValue(const std::string& name) {
    for (const Page& p : g_app.pages) {
        for (const ss::Section& s : p.sections) {
            for (const ss::Row& r : s.rows) {
                if (r.name == name) {
                    return r.value;
                }
            }
        }
    }
    return {};
}

const ss::SensorValue* FindSensor(const char* name) {
    for (const ss::SensorValue& s : g_app.lastSensors) {
        if (s.name == name) {
            return &s;
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------------------
// Blocks. Each returns its height; it draws only when the painter is drawing.
// ---------------------------------------------------------------------------------------
float PillWidth(Painter& p, const std::wstring& text) { return p.Measure(text, F11B).width + 20.0f; }

float Pill(Painter& p, float x, float y, const std::wstring& text, D2D1_COLOR_F bg, D2D1_COLOR_F fg) {
    const float w = PillWidth(p, text);
    p.Fill(Rect(x, y, w, 22.0f), bg, 11.0f);
    p.Text(text, F11B, Rect(x + 10.0f, y + 4.0f, w - 16.0f, 16.0f), fg);
    return w;
}

void ToneColors(Tone t, D2D1_COLOR_F& bg, D2D1_COLOR_F& fg) {
    switch (t) {
    case Tone::Good:
        bg = kGoodBg;
        fg = kGoodFg;
        break;
    case Tone::Bad:
        bg = kBadBg;
        fg = kBadFg;
        break;
    case Tone::Muted:
        bg = kCardInner;
        fg = kMuted;
        break;
    default:
        bg = kCardInner;
        fg = kText;
        break;
    }
}

void CheckIcon(Painter& p, float cx, float cy, Tone t) {
    D2D1_COLOR_F bg, fg;
    ToneColors(t, bg, fg);
    p.Circle(cx, cy, 8.0f, bg);
    if (t == Tone::Good) {
        p.Line(cx - 3.5f, cy + 0.2f, cx - 1.0f, cy + 2.6f, fg, 1.8f);
        p.Line(cx - 1.0f, cy + 2.6f, cx + 3.8f, cy - 2.6f, fg, 1.8f);
    } else if (t == Tone::Bad) {
        p.Line(cx - 2.8f, cy - 2.8f, cx + 2.8f, cy + 2.8f, fg, 1.8f);
        p.Line(cx + 2.8f, cy - 2.8f, cx - 2.8f, cy + 2.8f, fg, 1.8f);
    } else {
        p.Line(cx - 3.0f, cy, cx + 3.0f, cy, fg, 1.8f);
    }
}

std::string ShortValue(const std::string& v) {
    if (v.rfind("Tier ", 0) == 0) {
        return v.substr(5);
    }
    if (v == "Supported" || v == "Enabled") {
        return "Yes";
    }
    if (v == "Not supported" || v == "Disabled") {
        return "No";
    }
    if (v == "Not reported") {
        return "n/a";
    }
    return v;
}

// Sections of short yes/no/tier values become a two-column grid of check chips.
bool ChipSection(const ss::Section& s) {
    if (s.rows.size() < 3) {
        return false;
    }
    for (const ss::Row& r : s.rows) {
        if (Classify(r.value) == Tone::Neutral || ShortValue(r.value).size() > 6 || r.name.size() > 34) {
            return false;
        }
    }
    return true;
}

void CardTitle(Painter& p, float x, float y, float w, const std::string& title) {
    p.Text(W(title), F13B, Rect(x, y, w, 20.0f), kText);
}

float SectionCard(Painter& p, float x, float y, float w, const ss::Section& s) {
    const float in = 14.0f;
    const float iw = w - 2 * in;
    const bool chips = ChipSection(s);
    const std::size_t chipRows = (s.rows.size() + 1) / 2;
    const float body = chips ? static_cast<float>(chipRows) * 38.0f - 4.0f : static_cast<float>(s.rows.size()) * 30.0f;
    const float h = in + 28.0f + body + in - 2.0f;
    if (!p.Drawing()) {
        return h;
    }
    p.Card(Rect(x, y, w, h));
    CardTitle(p, x + in, y + in, iw, s.title);
    const float cy = y + in + 28.0f;
    if (chips) {
        const float colW = (iw - 8.0f) / 2.0f;
        for (std::size_t i = 0; i < s.rows.size(); ++i) {
            const float cx = x + in + static_cast<float>(i % 2) * (colW + 8.0f);
            const float ry = cy + static_cast<float>(i / 2) * 38.0f;
            const ss::Row& r = s.rows[i];
            p.Fill(Rect(cx, ry, colW, 34.0f), kCardInner, 8.0f);
            CheckIcon(p, cx + 18.0f, ry + 17.0f, Classify(r.value));
            const std::wstring v = W(ShortValue(r.value));
            const float vw = p.Measure(v, F12).width;
            p.Text(W(r.name), F12, Rect(cx + 32.0f, ry + 8.0f, colW - 32.0f - vw - 16.0f, 18.0f), kText);
            p.Text(v, F12, Rect(cx + colW - vw - 10.0f, ry + 8.0f, vw + 2.0f, 18.0f), kMuted);
        }
        return h;
    }
    for (std::size_t i = 0; i < s.rows.size(); ++i) {
        const ss::Row& r = s.rows[i];
        const float ry = cy + static_cast<float>(i) * 30.0f;
        const Tone t = Classify(r.value);
        const std::wstring v = W(r.value);
        float vw = 0;
        if (t == Tone::Good || t == Tone::Bad) {
            vw = std::min(PillWidth(p, v), iw * 0.62f);
            D2D1_COLOR_F bg, fg;
            ToneColors(t, bg, fg);
            const float px = x + in + iw - vw;
            p.Fill(Rect(px, ry + 4.0f, vw, 22.0f), bg, 11.0f);
            p.Text(v, F11B, Rect(px + 10.0f, ry + 8.0f, vw - 16.0f, 16.0f), fg);
        } else {
            vw = std::min(p.Measure(v, F12B).width + 2.0f, iw * 0.62f);
            p.Text(v, F12B, Rect(x + in + iw - vw, ry + 6.0f, vw, 18.0f), t == Tone::Muted ? kMuted : kText,
                   DWRITE_TEXT_ALIGNMENT_TRAILING);
        }
        p.Text(W(r.name), F12, Rect(x + in, ry + 6.0f, iw - vw - 12.0f, 18.0f), kMuted);
        if (i + 1 < s.rows.size()) {
            p.Fill(Rect(x + in, ry + 29.0f, iw, 1.0f), kDivider);
        }
    }
    return h;
}

std::string Upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    return s;
}

float Hero(Painter& p, float x, float y, float w) {
    const AdapterInfo* a = CurrentAdapter();
    if (a == nullptr) {
        return 0;
    }
    const float h = 142.0f;
    if (!p.Drawing()) {
        return h;
    }
    const D2D1_COLOR_F vc = VendorColor(a->vendorId);
    // Card with a soft vendor-coloured disc in the corner, clipped to the rounded card.
    p.Fill(Rect(x, y, w, h), kCard, 14.0f);
    ss::ComPtr<ID2D1RoundedRectangleGeometry> geo;
    g_gfx.d2d->CreateRoundedRectangleGeometry(D2D1::RoundedRect(Rect(x, y, w, h), 14.0f, 14.0f), geo.Put());
    if (geo) {
        p.Target()->PushLayer(D2D1::LayerParameters(D2D1::InfiniteRect(), geo.Get()), nullptr);
        D2D1_COLOR_F soft = vc;
        soft.a = 0.13f;
        p.Circle(x + w - 50.0f, y + 50.0f, 90.0f, soft);
        p.Target()->PopLayer();
    }
    p.Stroke(Rect(x, y, w, h), kBorder, 14.0f);

    const std::string vendor = ss::VendorName(a->vendorId);
    const std::string arch = FindValue("Architecture");
    std::string eyebrow = vendor;
    if (!arch.empty()) {
        eyebrow += "  \xC2\xB7  " + arch;
    } else if (a->software) {
        eyebrow += "  \xC2\xB7  software";
    }
    D2D1_COLOR_F light = vc;
    light.r = std::min(1.0f, light.r * 0.6f + 0.4f);
    light.g = std::min(1.0f, light.g * 0.6f + 0.4f);
    light.b = std::min(1.0f, light.b * 0.6f + 0.4f);
    p.Circle(x + 22.0f, y + 25.0f, 4.0f, vc);
    p.Text(W(Upper(eyebrow)), F11B, Rect(x + 32.0f, y + 17.0f, w - 50.0f, 16.0f), light);

    std::string title = a->name;
    if (title.rfind(vendor + " ", 0) == 0) {
        title = title.substr(vendor.size() + 1);
    }
    p.Text(W(title), F26B, Rect(x + 18.0f, y + 34.0f, w - 36.0f, 36.0f), kText);

    std::string sub;
    const std::string partner = FindValue("Board partner");
    if (!partner.empty()) {
        sub = partner + "  \xC2\xB7  ";
    }
    const std::string nv = FindValue("NVIDIA driver");
    sub += "Driver " + (nv.empty() ? FindValue("Driver version") : nv);
    const std::string date = FindValue("Driver date");
    if (!date.empty() && date != "Not reported") {
        sub += "  \xC2\xB7  " + date;
    }
    p.Text(W(sub), F12, Rect(x + 18.0f, y + 72.0f, w - 36.0f, 18.0f), kMuted);

    float bx = x + 18.0f;
    const float by = y + 102.0f;
    const auto badge = [&](const std::string& text, D2D1_COLOR_F bg, D2D1_COLOR_F fg) {
        const std::wstring t = W(text);
        if (bx + PillWidth(p, t) <= x + w - 12.0f) {
            bx += Pill(p, bx, by, t, bg, fg) + 6.0f;
        }
    };
    std::string dx = FindValue("DirectX support");
    if (const auto paren = dx.find(" ("); paren != std::string::npos) {
        dx = dx.substr(0, paren);
    }
    if (!dx.empty()) {
        badge(dx, kGoodBg, kGoodFg);
    }
    const std::string sm = FindValue("Shader model");
    if (!sm.empty() && sm != "Unknown") {
        badge("Shader Model " + sm, kInfoBg, kInfoFg);
    }
    const std::string rt = FindValue("Raytracing");
    if (rt.rfind("Tier ", 0) == 0) {
        badge("Raytracing " + rt.substr(5), kOrangeBg, kOrangeFg);
    }
    if (FindValue("Resizable BAR (GPU upload heaps)") == "Enabled") {
        badge("Resizable BAR", kPurpleBg, kPurpleFg);
    }
    return h;
}

float Tiles(Painter& p, float x, float y, float w) {
    const AdapterInfo* a = CurrentAdapter();
    if (a == nullptr) {
        return 0;
    }
    const float h = 80.0f;
    if (!p.Drawing()) {
        return h;
    }
    struct T {
        std::string label, value, sub;
    };
    std::vector<T> tiles;
    {
        const std::uint64_t mem = a->dedicatedVideo > 0 ? a->dedicatedVideo : a->sharedSystem;
        const double gb = static_cast<double>(mem) / (1024.0 * 1024.0 * 1024.0);
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.*f GB", (gb >= 10.0 || gb - static_cast<double>(static_cast<int>(gb)) < 0.05) ? 0 : 1, gb);
        const std::string bus = FindValue("Memory bus width");
        tiles.push_back({"VRAM", buf, a->dedicatedVideo > 0 ? (bus.empty() ? "Dedicated" : bus) : "Shared"});
    }
    const std::string cores = FindValue("CUDA cores");
    if (!cores.empty()) {
        tiles.push_back({"Shaders", cores, "CUDA " + FindValue("CUDA compute capability")});
    } else {
        tiles.push_back({"Shader model", FindValue("Shader model"), "Highest"});
    }
    std::string clock = FindValue("Max GPU clock");
    if (!clock.empty()) {
        if (const auto sp = clock.find(' '); sp != std::string::npos) {
            clock = clock.substr(0, sp);
        }
        tiles.push_back({"Max clock", clock, "MHz"});
    } else {
        const std::string fl = FindValue("Feature level");
        tiles.push_back({"Feature level", fl.empty() ? "n/a" : fl, "Direct3D 12"});
    }
    const std::string bus = FindValue("Bus interface (current)");
    const auto xpos = bus.rfind(" x");
    if (xpos != std::string::npos) {
        tiles.push_back({"Bus", bus.substr(xpos + 1), bus.substr(0, bus.find(" ("))});
    } else {
        tiles.push_back({"Bus", "n/a", a->software ? "Software" : "Not reported"});
    }
    const float tw = (w - 3 * 8.0f) / 4.0f;
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        const float tx = x + static_cast<float>(i) * (tw + 8.0f);
        p.Card(Rect(tx, y, tw, h));
        p.Text(W(tiles[i].label), F11, Rect(tx + 12.0f, y + 11.0f, tw - 20.0f, 16.0f), kMuted);
        p.Text(W(tiles[i].value), F22B, Rect(tx + 12.0f, y + 26.0f, tw - 20.0f, 30.0f), kText);
        p.Text(W(tiles[i].sub), F11, Rect(tx + 12.0f, y + 57.0f, tw - 20.0f, 16.0f), kMuted);
    }
    return h;
}

struct Bar {
    std::string label;
    std::string value;
    double fraction;
    D2D1_COLOR_F color;
};

float BarsCard(Painter& p, float x, float y, float w, const std::string& title, const std::vector<Bar>& bars) {
    if (bars.empty()) {
        return 0;
    }
    const float in = 14.0f;
    const std::size_t rows = (bars.size() + 1) / 2;
    const float h = in + 28.0f + static_cast<float>(rows) * 36.0f + in - 6.0f;
    if (!p.Drawing()) {
        return h;
    }
    p.Card(Rect(x, y, w, h));
    CardTitle(p, x + in, y + in, w - 2 * in, title);
    const float colW = (w - 2 * in - 16.0f) / 2.0f;
    for (std::size_t i = 0; i < bars.size(); ++i) {
        const float bx = x + in + static_cast<float>(i % 2) * (colW + 16.0f);
        const float by = y + in + 28.0f + static_cast<float>(i / 2) * 36.0f;
        const std::wstring v = W(bars[i].value);
        const float vw = p.Measure(v, F12B).width + 2.0f;
        p.Text(W(bars[i].label), F12, Rect(bx, by, colW - vw - 8.0f, 18.0f), kMuted);
        p.Text(v, F12B, Rect(bx + colW - vw, by, vw, 18.0f), kText, DWRITE_TEXT_ALIGNMENT_TRAILING);
        p.Fill(Rect(bx, by + 22.0f, colW, 6.0f), kTrack, 3.0f);
        const float f = static_cast<float>(std::clamp(bars[i].fraction, 0.0, 1.0));
        if (f > 0.0f) {
            p.Fill(Rect(bx, by + 22.0f, std::max(6.0f, colW * f), 6.0f), bars[i].color, 3.0f);
        }
    }
    return h;
}

double PowerLimitW() {
    const std::string pl = FindValue("Power limit");
    return pl.empty() ? 0.0 : std::atof(pl.c_str());
}

std::vector<Bar> LiveBars() {
    std::vector<Bar> bars;
    const AdapterInfo* a = CurrentAdapter();
    if (const auto* t = FindSensor("GPU temperature")) {
        bars.push_back({"GPU temperature", ss::Fixed(t->value, 0, t->unit), t->value / 100.0, kBlue});
    }
    const ss::SensorValue* load = FindSensor("GPU load");
    if (load == nullptr) {
        load = FindSensor("3D engine load");
    }
    if (load != nullptr) {
        bars.push_back({load->name, ss::Fixed(load->value, 0, "%"), load->value / 100.0, kGreen});
    }
    if (const auto* pw = FindSensor("Board power draw")) {
        const double limit = PowerLimitW();
        bars.push_back({"Board power", ss::Fixed(pw->value, 0, "W") + (limit > 0 ? " / " + ss::Fixed(limit, 0, "W") : ""),
                        limit > 0 ? pw->value / limit : 0.0, kOrange});
    }
    const ss::SensorValue* mem = FindSensor("Memory used (NVML)");
    if (mem == nullptr) {
        mem = FindSensor("Dedicated memory used");
    }
    if (mem != nullptr && a != nullptr && a->dedicatedVideo > 0) {
        const double total = static_cast<double>(a->dedicatedVideo) / (1024.0 * 1024.0);
        bars.push_back({"VRAM used", ss::Fixed(mem->value, 0, "") + " / " + ss::Fixed(total, 0, "MB"), mem->value / total,
                        kPurple});
    }
    return bars;
}

float SensorTiles(Painter& p, float x, float y, float w) {
    if (g_app.lastSensors.empty()) {
        const float h = 70.0f;
        if (p.Drawing()) {
            p.Card(Rect(x, y, w, h));
            p.Text(g_app.sensorsSampled ? L"No sensors available for this adapter" : L"Waiting for data...", F12,
                   Rect(x + 14.0f, y + 26.0f, w - 28.0f, 18.0f), kMuted);
        }
        return h;
    }
    const float tw = (w - 8.0f) / 2.0f;
    const float th = 86.0f;
    const std::size_t rows = (g_app.lastSensors.size() + 1) / 2;
    const float h = static_cast<float>(rows) * (th + 8.0f) - 8.0f;
    if (!p.Drawing()) {
        return h;
    }
    const AdapterInfo* a = CurrentAdapter();
    const D2D1_COLOR_F palette[] = {kBlue, kGreen, kOrange, kPurple};
    for (std::size_t i = 0; i < g_app.lastSensors.size(); ++i) {
        const ss::SensorValue& s = g_app.lastSensors[i];
        const SensorStats& st = g_app.stats[s.name];
        const float tx = x + static_cast<float>(i % 2) * (tw + 8.0f);
        const float ty = y + static_cast<float>(i / 2) * (th + 8.0f);
        p.Card(Rect(tx, ty, tw, th));
        p.Text(W(s.name), F11, Rect(tx + 12.0f, ty + 10.0f, tw - 24.0f, 16.0f), kMuted);
        p.Text(W(ss::Fixed(s.value, s.decimals, s.unit)), F18B, Rect(tx + 12.0f, ty + 26.0f, tw - 24.0f, 26.0f), kText);
        p.Text(W("min " + ss::Fixed(st.min, s.decimals, "") + "    max " + ss::Fixed(st.max, s.decimals, "")), F11,
               Rect(tx + 12.0f, ty + 54.0f, tw - 24.0f, 16.0f), kMuted);
        double frac = -1;
        if (s.unit == "%" || s.unit == "\xC2\xB0" "C") {
            frac = s.value / 100.0;
        } else if (s.unit == "W" && PowerLimitW() > 0) {
            frac = s.value / PowerLimitW();
        } else if (s.unit == "MB" && a != nullptr && a->dedicatedVideo > 0 && s.name != "Shared memory used") {
            frac = s.value / (static_cast<double>(a->dedicatedVideo) / (1024.0 * 1024.0));
        }
        if (frac >= 0) {
            p.Fill(Rect(tx + 12.0f, ty + th - 13.0f, tw - 24.0f, 5.0f), kTrack, 2.5f);
            const float f = static_cast<float>(std::clamp(frac, 0.0, 1.0));
            if (f > 0) {
                p.Fill(Rect(tx + 12.0f, ty + th - 13.0f, std::max(5.0f, (tw - 24.0f) * f), 5.0f), palette[i % 4], 2.5f);
            }
        }
    }
    return h;
}

float WrappedText(Painter& p, float x, float y, float w, const std::wstring& text, D2D1_COLOR_F c) {
    const float h = p.Measure(text, F12W, w).height;
    p.Text(text, F12W, Rect(x, y, w, h + 2.0f), c);
    return h;
}

// ---------------------------------------------------------------------------------------
// Saved benchmark history: %LOCALAPPDATA%\ShaderScope\benchmark-history.tsv
// ---------------------------------------------------------------------------------------
std::wstring HistoryPath() {
    wchar_t base[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return {};
    }
    std::wstring dir = std::wstring(base) + L"\\ShaderScope";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir + L"\\benchmark-history.tsv";
}

std::vector<ss::HistoryRecord> LoadHistory() {
    std::vector<ss::HistoryRecord> out;
    const std::wstring path = HistoryPath();
    HANDLE f = path.empty() ? INVALID_HANDLE_VALUE
                            : CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        return out;
    }
    std::string text;
    char buf[4096];
    DWORD got = 0;
    while (ReadFile(f, buf, sizeof buf, &got, nullptr) && got > 0) {
        text.append(buf, got);
    }
    CloseHandle(f);
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::string line = text.substr(start, end - start);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        ss::HistoryRecord r;
        if (ss::ParseHistoryLine(line, r)) {
            out.push_back(r);
        }
        start = end + 1;
    }
    return out;
}

std::vector<ss::HistoryRecord> g_history;

double ResultNumber(const std::vector<ss::BenchResult>& results, const char* id) {
    for (const ss::BenchResult& r : results) {
        if (r.id == id && r.ok) {
            return r.number;
        }
    }
    return 0;
}

std::string DriverLabel() {
    const std::string nv = FindValue("NVIDIA driver");
    return nv.empty() ? FindValue("Driver version") : nv;
}

bool SaveHistory(const std::vector<ss::BenchResult>& results, const std::string& gpu) {
    const std::wstring path = HistoryPath();
    if (path.empty()) {
        return false;
    }
    ss::HistoryRecord r;
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char date[32];
    std::snprintf(date, sizeof date, "%04u-%02u-%02u %02u:%02u", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute);
    r.date = date;
    r.gpu = gpu;
    r.driver = DriverLabel();
    r.version = SS_VERSION_STRING;
    r.fp16Tflops = ResultNumber(results, "fp16-gemm") / 1e12;
    r.fp32GemmTflops = ResultNumber(results, "fp32-gemm") / 1e12;
    r.fp32Tflops = ResultNumber(results, "fp32-compute") / 1e12;
    r.bandwidthGBs = ResultNumber(results, "bandwidth");
    r.nbodyTflops = ResultNumber(results, "nbody") / 1e12;
    HANDLE f = CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        return false;
    }
    LARGE_INTEGER size{};
    GetFileSizeEx(f, &size);
    std::string text;
    if (size.QuadPart == 0) {
        text = "# ShaderScope benchmark history: date, GPU, driver, version, FP16 tensor TFLOPS, "
               "FP32 GEMM TFLOPS, FP32 compute TFLOPS, bandwidth GB/s, N-body TFLOPS\r\n";
    }
    text += ss::FormatHistoryLine(r) + "\r\n";
    DWORD written = 0;
    const bool ok = WriteFile(f, text.data(), static_cast<DWORD>(text.size()), &written, nullptr) && written == text.size();
    CloseHandle(f);
    return ok;
}

// Saved runs for one GPU, newest first.
std::vector<ss::HistoryRecord> HistoryFor(const std::string& gpu) {
    std::vector<ss::HistoryRecord> out;
    for (auto it = g_history.rbegin(); it != g_history.rend(); ++it) {
        if (it->gpu == gpu) {
            out.push_back(*it);
        }
    }
    return out;
}

void Button(Painter& p, D2D1_RECT_F r, const wchar_t* text, int id, bool primary);

float HistoryCard(Painter& p, float x, float y, float w) {
    const AdapterInfo* a = CurrentAdapter();
    if (a == nullptr) {
        return 0;
    }
    const float in = 14.0f;
    const std::vector<ss::HistoryRecord> rows = HistoryFor(a->name);
    const std::size_t shown = std::min<std::size_t>(rows.size(), 8);
    const std::wstring empty = L"Nothing saved yet. Run the benchmark, then press Save results to compare later runs "
                               L"(for example after a driver update).";
    const float emptyH = p.Measure(empty, F11W, w - 2 * in).height;
    const float h = in + 28.0f + (shown == 0 ? emptyH : 24.0f + static_cast<float>(shown) * 26.0f) + in;
    if (!p.Drawing()) {
        return h;
    }
    p.Card(Rect(x, y, w, h));
    CardTitle(p, x + in, y + in, w - 2 * in, "Saved results for this GPU");
    const float ty = y + in + 28.0f;
    if (shown == 0) {
        p.Text(empty, F11W, Rect(x + in, ty, w - 2 * in, emptyH + 2.0f), kMuted);
        return h;
    }
    // Columns: date, driver, tensor, FP32, bandwidth, N-body.
    const float iw = w - 2 * in;
    const float cols[] = {0.0f, 0.27f, 0.45f, 0.60f, 0.74f, 0.88f};
    const wchar_t* heads[] = {L"Date", L"Driver", L"Tensor TF", L"FP32 TF", L"GB/s", L"N-body TF"};
    for (int c = 0; c < 6; ++c) {
        const float cx = x + in + iw * cols[c];
        const float cw = (c < 5 ? iw * cols[c + 1] : iw) - iw * cols[c];
        p.Text(heads[c], F11B, Rect(cx, ty, cw - 4.0f, 16.0f), kMuted,
               c >= 2 ? DWRITE_TEXT_ALIGNMENT_TRAILING : DWRITE_TEXT_ALIGNMENT_LEADING);
    }
    p.Fill(Rect(x + in, ty + 20.0f, iw, 1.0f), kDivider);
    for (std::size_t i = 0; i < shown; ++i) {
        const ss::HistoryRecord& r = rows[i];
        const ss::HistoryRecord* older = i + 1 < rows.size() ? &rows[i + 1] : nullptr;
        const float ry = ty + 26.0f + static_cast<float>(i) * 26.0f;
        const double vals[4] = {r.fp16Tflops, r.fp32Tflops, r.bandwidthGBs, r.nbodyTflops};
        const double prev[4] = {older ? older->fp16Tflops : 0, older ? older->fp32Tflops : 0,
                                older ? older->bandwidthGBs : 0, older ? older->nbodyTflops : 0};
        p.Text(W(r.date), F12, Rect(x + in, ry, iw * cols[1] - 4.0f, 18.0f), kText);
        p.Text(W(r.driver), F12, Rect(x + in + iw * cols[1], ry, iw * (cols[2] - cols[1]) - 4.0f, 18.0f), kText);
        for (int c = 0; c < 4; ++c) {
            const float cx = x + in + iw * cols[c + 2];
            const float cw = (c + 3 < 6 ? iw * cols[c + 3] : iw) - iw * cols[c + 2];
            D2D1_COLOR_F col = kText;
            // Green / red when a run differs from the one before it by more than 2%.
            if (prev[c] > 0 && vals[c] > 0) {
                const double change = vals[c] / prev[c] - 1.0;
                col = change > 0.02 ? kGoodFg : change < -0.02 ? kBadFg : kText;
            }
            p.Text(vals[c] > 0 ? W(ss::Fixed(vals[c], c == 2 ? 0 : 2, "")) : L"-", F12B, Rect(cx, ry, cw - 4.0f, 18.0f),
                   col, DWRITE_TEXT_ALIGNMENT_TRAILING);
        }
    }
    return h;
}

double PowerLimitFor(const AdapterInfo& a) {
    ss::NvmlStatic spec;
    return ss::Nvml::Instance().ReadStatic(a, spec) ? spec.powerLimitW : 0.0;
}

double RunPeakW(const std::vector<ss::BenchResult>& results) {
    double peak = 0;
    for (const ss::BenchResult& r : results) {
        peak = std::max(peak, r.peakW);
    }
    return peak;
}

std::string PowerLineFor(const ss::BenchResult& r) {
    return ss::PowerLine(r.avgW, r.peakW, r.number, r.id != "bandwidth");
}

float BenchmarkView(Painter& p, float x, float y, float w) {
    std::lock_guard<std::mutex> guard(g_app.bench.lock);
    const BenchState& b = g_app.bench;
    const float in = 14.0f;
    float cy = y;

    // Intro card: what it measures, run button and progress.
    {
        const std::wstring intro =
            L"Measures tensor / neural throughput (FP16 matrix multiply through DirectML, which uses Tensor "
            L"cores where the GPU has them), FP32 shader compute, memory bandwidth and a physics simulation. "
            L"Warms the GPU up to boost clocks, then measures each test for about 3 seconds: about 30 "
            L"seconds in all. Close games and other GPU work first for stable numbers.";
        const float textH = p.Measure(intro, F12W, w - 2 * in).height;
        const std::string limitLine = b.running ? std::string() : ss::PowerLimitLine(RunPeakW(b.results), b.powerLimitW);
        const float h = in + 28.0f + textH + 14.0f + 34.0f + (b.running ? 34.0f : 0.0f) +
                        (limitLine.empty() ? 0.0f : 26.0f) + in;
        if (p.Drawing()) {
            p.Card(Rect(x, cy, w, h), 14.0f);
            CardTitle(p, x + in, cy + in, w - 2 * in, "GPU benchmark");
            WrappedText(p, x + in, cy + in + 28.0f, w - 2 * in, intro, kMuted);
            const float by = cy + in + 28.0f + textH + 14.0f;
            const std::wstring label = b.running ? L"Cancel" : (b.results.empty() ? L"Run benchmark" : L"Run again");
            const float bw = p.Measure(label, F12B).width + 36.0f;
            const D2D1_RECT_F br = Rect(x + in, by, bw, 34.0f);
            const bool hot = g_app.hover == kHitRunBench;
            if (b.running) {
                p.Fill(br, hot ? kHover : kCardInner, 8.0f);
                p.Stroke(br, kBorder, 8.0f);
            } else {
                p.Fill(br, hot ? kWhite : kText, 8.0f);
            }
            p.Text(label, F12B, Rect(br.left, by + 8.0f, bw, 18.0f), b.running ? kText : kBg, DWRITE_TEXT_ALIGNMENT_CENTER);
            g_app.hits.push_back({kHitRunBench, br});
            if (!b.running && !b.results.empty()) {
                const wchar_t* saveLabel = b.saved ? L"Saved \x2713" : L"Save results";
                const float sw = p.Measure(saveLabel, F12B).width + 36.0f;
                const D2D1_RECT_F sr = Rect(br.right + 8.0f, by, sw, 34.0f);
                if (b.saved) {
                    p.Fill(sr, kGoodBg, 8.0f);
                    p.Text(saveLabel, F12B, Rect(sr.left, by + 8.0f, sw, 18.0f), kGoodFg, DWRITE_TEXT_ALIGNMENT_CENTER);
                } else {
                    Button(p, sr, saveLabel, kHitSaveBench, false);
                }
            }
            if (b.running) {
                const float py = by + 34.0f + 12.0f;
                p.Fill(Rect(x + in, py, w - 2 * in, 6.0f), kTrack, 3.0f);
                p.Fill(Rect(x + in, py, std::max(6.0f, (w - 2 * in) * static_cast<float>(b.percent) / 100.0f), 6.0f),
                       kBlue, 3.0f);
                p.Text(W(b.stage + "  (" + std::to_string(b.percent) + "%)"), F11,
                       Rect(x + in, py + 10.0f, w - 2 * in, 16.0f), kMuted);
            }
            if (!limitLine.empty()) {
                // At or above the limit means the card was power-throttled during the run.
                const bool capped = b.powerLimitW > 0 && RunPeakW(b.results) >= b.powerLimitW * 0.97;
                const std::wstring note = W(limitLine) + (capped ? L"  \x2014  power-limited" : L"");
                p.Text(note, F11B, Rect(x + in, by + 34.0f + 10.0f, w - 2 * in, 16.0f), capped ? kOrangeFg : kMuted);
            }
        }
        cy += h + 10.0f;
    }

    // Live visualisations in their own window.
    {
        const std::wstring text =
            L"See the GPU at work in its own window: a galaxy collision with the same N-body math as the physics "
            L"test, neural-network art on Tensor cores, a network learning to draw (your own picture too), water, "
            L"sand, cloth, real-time ray tracing in four places, and FP32 versus INT8 side by side. Live FPS, GPU "
            L"time, throughput, clock and watts.";
        static const wchar_t* const kLabels[ss::kWatchSceneCount] = {L"Galaxy",     L"Neural art", L"AI learns",
                                                                     L"Water",      L"Sand",       L"Ray tracing",
                                                                     L"Cloth",      L"INT8"};
        const float textH = p.Measure(text, F12W, w - 2 * in).height;
        // Buttons flow left to right and wrap.
        float bx = 0, rowsH = 34.0f;
        float bw[ss::kWatchSceneCount];
        for (int i = 0; i < ss::kWatchSceneCount; ++i) {
            bw[i] = p.Measure(kLabels[i], F12B).width + 32.0f;
            if (bx > 0 && bx + bw[i] > w - 2 * in) {
                bx = 0;
                rowsH += 42.0f;
            }
            bx += bw[i] + 8.0f;
        }
        const float h = in + 28.0f + textH + 14.0f + rowsH + in;
        if (p.Drawing()) {
            p.Card(Rect(x, cy, w, h), 14.0f);
            CardTitle(p, x + in, cy + in, w - 2 * in, "Watch it live");
            WrappedText(p, x + in, cy + in + 28.0f, w - 2 * in, text, kMuted);
            float px = 0, py = cy + in + 28.0f + textH + 14.0f;
            for (int i = 0; i < ss::kWatchSceneCount; ++i) {
                if (px > 0 && px + bw[i] > w - 2 * in) {
                    px = 0;
                    py += 42.0f;
                }
                Button(p, Rect(x + in + px, py, bw[i], 34.0f), kLabels[i], kHitWatchGalaxy + i, false);
                px += bw[i] + 8.0f;
            }
        }
        cy += h + 10.0f;
    }

    // Result tiles.
    struct Spec {
        const char* id;
        const char* fallback;
        D2D1_COLOR_F accent;
    };
    const Spec specs[] = {
        {"fp16-gemm", "Tensor / neural (FP16 matrix multiply)", kGreen},
        {"fp32-gemm", "Neural baseline (FP32 matrix multiply)", kBlue},
        {"tensor-speedup", "Tensor speed-up (FP16 vs FP32)", kPurple},
        {"int8-gemm", "INT8 matrix multiply (DirectML)", kPurple},
        {"int8-dp4a", "INT8 dot products (DP4a shader)", kPurple},
        {"fp32-compute", "FP32 shader compute", kBlue},
        {"bandwidth", "Memory bandwidth", kOrange},
        {"nbody", "Physics simulation (N-body gravity)", kGreen},
    };
    const float tw = (w - 8.0f) / 2.0f;
    const float th = 152.0f;
    if (p.Drawing()) {
        for (std::size_t i = 0; i < std::size(specs); ++i) {
            const ss::BenchResult* r = nullptr;
            for (const ss::BenchResult& br : b.results) {
                if (br.id == specs[i].id) {
                    r = &br;
                }
            }
            const float tx = x + static_cast<float>(i % 2) * (tw + 8.0f);
            const float ty = cy + static_cast<float>(i / 2) * (th + 8.0f);
            p.Card(Rect(tx, ty, tw, th));
            p.Fill(Rect(tx + 12.0f, ty + 13.0f, 3.0f, 13.0f), specs[i].accent, 1.5f);
            p.Text(W(r != nullptr ? r->name : specs[i].fallback), F11B, Rect(tx + 21.0f, ty + 11.0f, tw - 33.0f, 16.0f),
                   kText);
            if (r != nullptr && r->ok) {
                const std::wstring v = W(r->id == "tensor-speedup" ? "\xC3\x97" + r->value : r->value);
                const float vw = p.Measure(v, F22B).width;
                p.Text(v, F22B, Rect(tx + 12.0f, ty + 32.0f, vw + 4.0f, 30.0f), kText);
                if (r->id != "tensor-speedup") {
                    p.Text(W(r->unit), F12B, Rect(tx + 18.0f + vw, ty + 42.0f, tw - vw - 30.0f, 18.0f), kMuted);
                }
                p.Text(W(r->detail), F11W, Rect(tx + 12.0f, ty + 66.0f, tw - 24.0f, 32.0f), kMuted);
                // Board power during the test and work per watt.
                if (const std::string pw = PowerLineFor(*r); !pw.empty() && r->id != "tensor-speedup") {
                    p.Text(W(pw), F11B, Rect(tx + 12.0f, ty + 100.0f, tw - 24.0f, 16.0f), kOrangeFg);
                }
                // Efficiency against the theoretical peak at the clocks seen during the test.
                const int pct = ss::PeakPercent(*r);
                const float by = ty + th - 30.0f;
                if (pct >= 0) {
                    const std::wstring label = W(std::to_string(pct) + "% ");
                    const float lw = p.Measure(label, F11B).width;
                    p.Text(label, F11B, Rect(tx + 12.0f, by, lw + 2.0f, 16.0f), kText);
                    p.Text(W(r->peakNote), F11, Rect(tx + 12.0f + lw, by, tw - 24.0f - lw, 16.0f), kMuted);
                    p.Fill(Rect(tx + 12.0f, by + 18.0f, tw - 24.0f, 5.0f), kTrack, 2.5f);
                    p.Fill(Rect(tx + 12.0f, by + 18.0f, std::max(5.0f, (tw - 24.0f) * std::min(1.0f, static_cast<float>(pct) / 100.0f)), 5.0f),
                           specs[i].accent, 2.5f);
                } else if (r->id != "tensor-speedup") {
                    p.Text(L"Peak unknown for this GPU", F11, Rect(tx + 12.0f, by + 6.0f, tw - 24.0f, 16.0f), kMuted);
                }
            } else {
                p.Text(r != nullptr ? W(r->value) : L"Not run yet", F12, Rect(tx + 12.0f, ty + 40.0f, tw - 24.0f, 18.0f),
                       r != nullptr ? kBadFg : kMuted);
            }
        }
    }
    cy += static_cast<float>((std::size(specs) + 1) / 2) * (th + 8.0f) + 2.0f;

    cy += HistoryCard(p, x, cy, w) + 10.0f;

    // What Windows can and cannot measure.
    {
        const std::wstring note =
            L"Tensor core use shows in the FP16 vs FP32 speed-up: RTX Tensor cores make FP16 matrix math "
            L"several times faster. Windows has no live counter for Tensor-core activity, so the Sensors tab "
            L"shows overall GPU, compute and memory load instead. Peak percentages use the GPU and memory "
            L"clocks measured during each test (NVIDIA, through NVML).";
        const float textH = p.Measure(note, F12W, w - 2 * in).height;
        const float h = in + 28.0f + textH + in;
        if (p.Drawing()) {
            p.Card(Rect(x, cy, w, h));
            CardTitle(p, x + in, cy + in, w - 2 * in, "About these numbers");
            WrappedText(p, x + in, cy + in + 28.0f, w - 2 * in, note, kMuted);
        }
        cy += h;
    }
    return cy - y;
}

float Content(Painter& p, float x, float y, float w) {
    if (g_app.tabs.empty()) {
        return 0;
    }
    const Tab& tab = g_app.tabs[static_cast<std::size_t>(g_app.tab)];
    float cy = y;
    const auto add = [&](float h) {
        if (h > 0) {
            cy += h + 10.0f;
        }
    };
    if (tab.kind == TabKind::Sensors) {
        add(SensorTiles(p, x, cy, w));
    } else if (tab.kind == TabKind::Benchmark) {
        add(BenchmarkView(p, x, cy, w));
    } else {
        if (tab.page == 0) {
            add(Hero(p, x, cy, w));
            add(Tiles(p, x, cy, w));
            add(BarsCard(p, x, cy, w, "Live", LiveBars()));
        }
        if (tab.page >= 0 && tab.page < static_cast<int>(g_app.pages.size())) {
            for (const ss::Section& s : g_app.pages[static_cast<std::size_t>(tab.page)].sections) {
                add(SectionCard(p, x, cy, w, s));
            }
        }
    }
    return cy - y;
}

// ---------------------------------------------------------------------------------------
// Whole window
// ---------------------------------------------------------------------------------------
float TabBar(Painter& p, float x, float y, float w) {
    float tx = x;
    float ty = y;
    for (std::size_t i = 0; i < g_app.tabs.size(); ++i) {
        const bool active = static_cast<int>(i) == g_app.tab;
        const std::wstring label = W(g_app.tabs[i].label);
        const float tw = p.Measure(label, active ? F12B : F12).width + 20.0f;
        if (tx + tw > x + w && tx > x) {
            tx = x;
            ty += 34.0f;
        }
        const D2D1_RECT_F r = Rect(tx, ty, tw, 28.0f);
        const int id = kHitTab0 + static_cast<int>(i);
        if (active) {
            p.Fill(r, kText, 14.0f);
        } else if (g_app.hover == id) {
            p.Fill(r, kHover, 14.0f);
        }
        p.Text(label, active ? F12B : F12, Rect(tx, ty + 6.0f, tw, 18.0f), active ? kBg : kMuted,
               DWRITE_TEXT_ALIGNMENT_CENTER);
        if (p.Drawing()) {
            g_app.hits.push_back({id, r});
        }
        tx += tw + 2.0f;
    }
    return ty + 28.0f - y;
}

void Button(Painter& p, D2D1_RECT_F r, const wchar_t* text, int id, bool primary) {
    const bool hot = g_app.hover == id;
    if (primary) {
        p.Fill(r, hot ? kWhite : kText, 8.0f);
    } else {
        p.Fill(r, hot ? kHover : kCard, 8.0f);
        p.Stroke(r, kBorder, 8.0f);
    }
    p.Text(text, F12B, Rect(r.left, r.top + 8.0f, r.right - r.left, 18.0f), primary ? kBg : kText,
           DWRITE_TEXT_ALIGNMENT_CENTER);
    g_app.hits.push_back({id, r});
}

void Footer(Painter& p, float wd, float hd) {
    const float y = hd - kFooterH;
    p.Fill(Rect(0, y, wd, kFooterH), kBg);
    p.Fill(Rect(0, y, wd, 1.0f), kBorder);
    const float bh = 34.0f;
    const float by = y + (kFooterH - bh) / 2.0f;
    float rx = wd - kPad;
    Button(p, Rect(rx - 78.0f, by, 78.0f, bh), L"Close", kHitClose, true);
    rx -= 78.0f + 8.0f;
    Button(p, Rect(rx - 80.0f, by, 80.0f, bh), L"Refresh", kHitRefresh, false);
    rx -= 80.0f + 8.0f;
    Button(p, Rect(rx - 100.0f, by, 100.0f, bh), L"Save Report", kHitSave, false);
    rx -= 100.0f + 8.0f;
    const D2D1_RECT_F dd = Rect(kPad, by, std::max(60.0f, rx - kPad), bh);
    p.Fill(dd, g_app.hover == kHitGpu ? kHover : kCard, 8.0f);
    p.Stroke(dd, kBorder, 8.0f);
    const AdapterInfo* a = CurrentAdapter();
    p.Text(a != nullptr ? W(a->name) : L"No GPU found", F12, Rect(dd.left + 10.0f, by + 8.0f, dd.right - dd.left - 34.0f, 18.0f),
           kText);
    const float cx = dd.right - 16.0f;
    const float cyc = by + bh / 2.0f;
    p.Line(cx - 4.0f, cyc - 2.0f, cx, cyc + 2.0f, kMuted, 1.5f);
    p.Line(cx, cyc + 2.0f, cx + 4.0f, cyc - 2.0f, kMuted, 1.5f);
    g_app.hits.push_back({kHitGpu, dd});
}

void PaintScene(Painter& p, float wd, float hd) {
    g_app.hits.clear();
    p.Fill(Rect(0, 0, wd, hd), kBg);
    const float tabsH = TabBar(p, kPad, 10.0f, wd - 2 * kPad);
    g_app.viewTop = 10.0f + tabsH + 12.0f;
    g_app.viewH = std::max(0.0f, hd - kFooterH - g_app.viewTop);
    const float cw = wd - 2 * kPad;

    Painter measure(nullptr);
    g_app.contentH = Content(measure, kPad, 0, cw);
    g_app.scrollY = std::clamp(g_app.scrollY, 0.0f, std::max(0.0f, g_app.contentH - g_app.viewH));

    if (p.Drawing()) {
        p.Target()->PushAxisAlignedClip(Rect(0, g_app.viewTop, wd, g_app.viewH), D2D1_ANTIALIAS_MODE_ALIASED);
        const std::size_t before = g_app.hits.size();
        Content(p, kPad, g_app.viewTop - g_app.scrollY, cw);
        // Content hits outside the visible area cannot be clicked.
        for (std::size_t i = before; i < g_app.hits.size(); ++i) {
            D2D1_RECT_F& r = g_app.hits[i].rect;
            r.top = std::max(r.top, g_app.viewTop);
            r.bottom = std::min(r.bottom, g_app.viewTop + g_app.viewH);
        }
        p.Target()->PopAxisAlignedClip();
        if (g_app.contentH > g_app.viewH + 1.0f) {
            const float track = g_app.viewH - 8.0f;
            const float thumbH = std::max(30.0f, track * g_app.viewH / g_app.contentH);
            const float maxScroll = g_app.contentH - g_app.viewH;
            const float ty = g_app.viewTop + 4.0f + (track - thumbH) * (g_app.scrollY / maxScroll);
            p.Fill(Rect(wd - 7.0f, ty, 4.0f, thumbH), g_app.dragging || g_app.hover == kHitThumb ? kMuted : kBorder, 2.0f);
            g_app.hits.push_back({kHitThumb, Rect(wd - 12.0f, ty, 12.0f, thumbH)});
        }
    }
    Footer(p, wd, hd);
}

// ---------------------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------------------
void BuildTabs() {
    g_app.tabs.clear();
    for (std::size_t i = 0; i < g_app.pages.size(); ++i) {
        std::string label = g_app.pages[i].title;
        if (label == "Graphics Card") {
            label = "Overview";
        } else if (label == "Shader Model") {
            label = "Shaders";
        } else if (label == "DirectX 11") {
            label = "DX11";
        }
        g_app.tabs.push_back({label, TabKind::Page, static_cast<int>(i)});
        if (i == 0) {
            g_app.tabs.push_back({"Sensors", TabKind::Sensors, -1});
        }
    }
    g_app.tabs.push_back({"Benchmark", TabKind::Benchmark, -1});
    g_app.tab = std::clamp(g_app.tab, 0, static_cast<int>(g_app.tabs.size()) - 1);
}

void SampleSensors() {
    if (!g_app.sensors) {
        return;
    }
    g_app.lastSensors = g_app.sensors->Sample();
    g_app.sensorsSampled = true;
    for (const ss::SensorValue& s : g_app.lastSensors) {
        SensorStats& st = g_app.stats[s.name];
        if (!st.seen) {
            st.min = st.max = s.value;
            st.seen = true;
        } else {
            st.min = std::min(st.min, s.value);
            st.max = std::max(st.max, s.value);
        }
    }
}

void LoadAdapter(int index) {
    if (g_app.adapters.empty()) {
        g_app.pages = {Page{"Graphics Card", {ss::Section{"Graphics", {{"Adapters", "No GPU found"}}}}}};
        BuildTabs();
        return;
    }
    g_app.current = std::clamp(index, 0, static_cast<int>(g_app.adapters.size()) - 1);
    const AdapterInfo& a = g_app.adapters[static_cast<std::size_t>(g_app.current)];
    g_app.pages = ss::CollectPages(a);
    g_app.sensors = std::make_unique<ss::Sensors>(a);
    g_app.stats.clear();
    g_app.lastSensors.clear();
    g_app.sensorsSampled = false;
    SampleSensors();
    {
        std::lock_guard<std::mutex> guard(g_app.bench.lock);
        if (!g_app.bench.running) {
            g_app.bench.results.clear();
            g_app.bench.saved = false;
        }
    }
    BuildTabs();
    g_app.scrollY = 0;
}

void Invalidate() {
    if (g_app.wnd != nullptr) {
        InvalidateRect(g_app.wnd, nullptr, FALSE);
    }
}

void StartBenchmark() {
    BenchState& b = g_app.bench;
    if (b.worker.joinable()) {
        b.worker.join();
    }
    const AdapterInfo* a = CurrentAdapter();
    if (a == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> guard(b.lock);
        b.running = true;
        b.stage = "Starting";
        b.percent = 0;
        b.results.clear();
    }
    b.cancel = false;
    const AdapterInfo adapter = *a;
    HWND wnd = g_app.wnd;
    b.saved = false;
    b.worker = std::thread([adapter, wnd]() {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        BenchState& st = g_app.bench;
        std::vector<ss::BenchResult> results = ss::RunBenchmarks(
            adapter,
            [wnd](const std::string& stage, int pct) {
                {
                    std::lock_guard<std::mutex> guard(g_app.bench.lock);
                    g_app.bench.stage = stage;
                    g_app.bench.percent = pct;
                }
                PostMessageW(wnd, WM_BENCH_UPDATE, 0, 0);
            },
            st.cancel);
        {
            std::lock_guard<std::mutex> guard(st.lock);
            st.results = std::move(results);
            st.powerLimitW = PowerLimitFor(adapter);
            st.running = false;
        }
        PostMessageW(wnd, WM_BENCH_UPDATE, 0, 0);
        CoUninitialize();
    });
}

void StopBenchmark() {
    g_app.bench.cancel = true;
    if (g_app.bench.worker.joinable()) {
        g_app.bench.worker.join();
    }
}

// ---------------------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------------------
std::string BenchText(const std::vector<ss::BenchResult>& results, double powerLimitW) {
    std::string out;
    for (const ss::BenchResult& r : results) {
        std::string name = r.name;
        if (name.size() < 44) {
            name.append(44 - name.size(), ' ');
        }
        std::string line = r.ok ? r.value + " " + r.unit + "  (" + r.detail + ")" : "FAILED: " + r.value;
        if (const int pct = ss::PeakPercent(r); pct >= 0) {
            line += "  [" + std::to_string(pct) + "% " + r.peakNote + "]";
        }
        if (r.ok) {
            if (const std::string pw = PowerLineFor(r); !pw.empty()) {
                line += "  {" + pw + "}";
            }
        }
        out += "  " + name + " " + line + "\n";
    }
    if (const std::string lim = ss::PowerLimitLine(RunPeakW(results), powerLimitW); !lim.empty()) {
        out += "  " + lim + "\n";
    }
    return out;
}

std::string Header() {
    std::string out = "ShaderScope " SS_VERSION_STRING " - GPU and DirectX feature report\n";
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char date[64];
    std::snprintf(date, sizeof date, "Generated: %04u-%02u-%02u %02u:%02u\n", st.wYear, st.wMonth, st.wDay, st.wHour,
                  st.wMinute);
    return out + date;
}

std::string BuildReport(const std::vector<AdapterInfo>& adapters, const std::vector<ss::BenchResult>* bench) {
    std::string out = Header();
    if (adapters.empty()) {
        out += "\nNo GPU found.\n";
    }
    for (std::size_t i = 0; i < adapters.size(); ++i) {
        std::vector<Page> pages = ss::CollectPages(adapters[i]);
        ss::Sensors sensors(adapters[i]);
        Sleep(1000); // rate counters need two samples
        Page live{"Sensors", {ss::Section{"Snapshot", {}}}};
        for (const ss::SensorValue& s : sensors.Sample()) {
            live.sections[0].rows.push_back({s.name, ss::Fixed(s.value, s.decimals, s.unit)});
        }
        pages.insert(pages.begin() + 1, std::move(live));
        out += ss::RenderReport("\n######## GPU " + std::to_string(i) + ": " + adapters[i].name + " ########\n", pages);
        if (bench != nullptr && !bench->empty()) {
            out += "\n==== Benchmark ====\n\n" + BenchText(*bench, PowerLimitFor(adapters[i]));
        }
    }
    return out;
}

bool WriteUtf8File(const std::wstring& path, const std::string& text) {
    HANDLE f = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        return false;
    }
    DWORD written = 0;
    const bool ok = WriteFile(f, text.data(), static_cast<DWORD>(text.size()), &written, nullptr) && written == text.size();
    CloseHandle(f);
    return ok;
}

void SaveReportDialog() {
    const AdapterInfo* a = CurrentAdapter();
    if (a == nullptr) {
        return;
    }
    wchar_t file[MAX_PATH] = L"ShaderScope report.txt";
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof ofn;
    ofn.hwndOwner = g_app.wnd;
    ofn.lpstrFilter = L"Text files (*.txt)\0*.txt\0All files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = L"txt";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
    if (!GetSaveFileNameW(&ofn)) {
        return;
    }
    std::vector<ss::BenchResult> bench;
    {
        std::lock_guard<std::mutex> guard(g_app.bench.lock);
        bench = g_app.bench.results;
    }
    HCURSOR old = SetCursor(LoadCursorW(nullptr, IDC_WAIT));
    const bool ok = WriteUtf8File(file, BuildReport({*a}, &bench));
    SetCursor(old);
    MessageBoxW(g_app.wnd, ok ? L"Report saved." : L"Could not save the report.", L"ShaderScope",
                ok ? MB_ICONINFORMATION : MB_ICONWARNING);
}

// Ctrl+C: the current tab as text.
void CopyTab() {
    if (g_app.tabs.empty()) {
        return;
    }
    const Tab& tab = g_app.tabs[static_cast<std::size_t>(g_app.tab)];
    std::string text;
    if (tab.kind == TabKind::Page) {
        text = ss::RenderReport("", {g_app.pages[static_cast<std::size_t>(tab.page)]});
    } else if (tab.kind == TabKind::Sensors) {
        for (const ss::SensorValue& s : g_app.lastSensors) {
            text += s.name + "\t" + ss::Fixed(s.value, s.decimals, s.unit) + "\n";
        }
    } else {
        std::lock_guard<std::mutex> guard(g_app.bench.lock);
        text = BenchText(g_app.bench.results, g_app.bench.powerLimitW);
    }
    std::wstring w;
    for (const wchar_t ch : W(text)) {
        if (ch == L'\n') {
            w += L'\r';
        }
        w += ch;
    }
    if (w.empty() || !OpenClipboard(g_app.wnd)) {
        return;
    }
    EmptyClipboard();
    const SIZE_T bytes = (w.size() + 1) * sizeof(wchar_t);
    HGLOBAL mem = GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (mem != nullptr) {
        std::memcpy(GlobalLock(mem), w.c_str(), bytes);
        GlobalUnlock(mem);
        if (SetClipboardData(CF_UNICODETEXT, mem) == nullptr) {
            GlobalFree(mem);
        }
    }
    CloseClipboard();
}

// ---------------------------------------------------------------------------------------
// Rendering to the window and to PNG
// ---------------------------------------------------------------------------------------
void Render() {
    if (!g_app.rt) {
        RECT rc{};
        GetClientRect(g_app.wnd, &rc);
        const D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
            D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1::PixelFormat(), static_cast<float>(g_app.dpi),
            static_cast<float>(g_app.dpi));
        g_gfx.d2d->CreateHwndRenderTarget(
            props,
            D2D1::HwndRenderTargetProperties(g_app.wnd, D2D1::SizeU(static_cast<UINT32>(rc.right), static_cast<UINT32>(rc.bottom))),
            g_app.rt.Put());
        if (!g_app.rt) {
            return;
        }
    }
    g_app.rt->BeginDraw();
    {
        Painter p(g_app.rt.Get());
        const D2D1_SIZE_F size = g_app.rt->GetSize();
        PaintScene(p, size.width, size.height);
    }
    if (g_app.rt->EndDraw() == static_cast<HRESULT>(D2DERR_RECREATE_TARGET)) {
        g_app.rt.Reset();
    }
}

bool SaveScenePng(const std::wstring& path, float widthDip, float heightDip, float dpi) {
    ss::ComPtr<IWICImagingFactory> wic;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_IWICImagingFactory,
                                wic.PutVoid()))) {
        return false;
    }
    const UINT pw = static_cast<UINT>(widthDip * dpi / 96.0f);
    const UINT ph = static_cast<UINT>(heightDip * dpi / 96.0f);
    ss::ComPtr<IWICBitmap> bmp;
    if (FAILED(wic->CreateBitmap(pw, ph, GUID_WICPixelFormat32bppPBGRA, WICBitmapCacheOnLoad, bmp.Put()))) {
        return false;
    }
    ss::ComPtr<ID2D1RenderTarget> rt;
    const D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
        D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED), dpi,
        dpi);
    if (FAILED(g_gfx.d2d->CreateWicBitmapRenderTarget(bmp.Get(), props, rt.Put()))) {
        return false;
    }
    rt->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
    rt->BeginDraw();
    {
        Painter p(rt.Get());
        PaintScene(p, widthDip, heightDip);
    }
    if (FAILED(rt->EndDraw())) {
        return false;
    }
    ss::ComPtr<IWICStream> stream;
    ss::ComPtr<IWICBitmapEncoder> enc;
    ss::ComPtr<IWICBitmapFrameEncode> frame;
    return SUCCEEDED(wic->CreateStream(stream.Put())) &&
           SUCCEEDED(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) &&
           SUCCEEDED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, enc.Put())) &&
           SUCCEEDED(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache)) &&
           SUCCEEDED(enc->CreateNewFrame(frame.Put(), nullptr)) && SUCCEEDED(frame->Initialize(nullptr)) &&
           SUCCEEDED(frame->WriteSource(bmp.Get(), nullptr)) && SUCCEEDED(frame->Commit()) && SUCCEEDED(enc->Commit());
}

// ---------------------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------------------
D2D1_POINT_2F ToDip(LPARAM lp) {
    const float s = 96.0f / static_cast<float>(g_app.dpi);
    return D2D1::Point2F(static_cast<float>(GET_X_LPARAM(lp)) * s, static_cast<float>(GET_Y_LPARAM(lp)) * s);
}

int HitTest(float x, float y) {
    for (auto it = g_app.hits.rbegin(); it != g_app.hits.rend(); ++it) {
        if (Inside(it->rect, x, y)) {
            return it->id;
        }
    }
    return kHitNone;
}

void ScrollBy(float dy) {
    g_app.scrollY = std::clamp(g_app.scrollY + dy, 0.0f, std::max(0.0f, g_app.contentH - g_app.viewH));
    Invalidate();
}

void SelectTab(int t) {
    if (t != g_app.tab) {
        g_app.tab = t;
        g_app.scrollY = 0;
        Invalidate();
    }
}

void ShowGpuMenu() {
    if (g_app.adapters.size() < 2) {
        return;
    }
    HMENU menu = CreatePopupMenu();
    for (std::size_t i = 0; i < g_app.adapters.size(); ++i) {
        const std::wstring n = W(g_app.adapters[i].name);
        AppendMenuW(menu, MF_STRING | (static_cast<int>(i) == g_app.current ? MF_CHECKED : 0u),
                    static_cast<UINT_PTR>(i + 1), n.c_str());
    }
    D2D1_RECT_F r{};
    for (const Hit& h : g_app.hits) {
        if (h.id == kHitGpu) {
            r = h.rect;
        }
    }
    POINT pt{static_cast<LONG>(r.left * static_cast<float>(g_app.dpi) / 96.0f),
             static_cast<LONG>(r.top * static_cast<float>(g_app.dpi) / 96.0f)};
    ClientToScreen(g_app.wnd, &pt);
    const int pick = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_BOTTOMALIGN | TPM_LEFTALIGN, pt.x, pt.y, 0, g_app.wnd, nullptr);
    DestroyMenu(menu);
    if (pick > 0 && pick - 1 != g_app.current) {
        HCURSOR old = SetCursor(LoadCursorW(nullptr, IDC_WAIT));
        LoadAdapter(pick - 1);
        SetCursor(old);
        Invalidate();
    }
}

void OnClick(int id) {
    if (id >= kHitTab0) {
        SelectTab(id - kHitTab0);
        return;
    }
    switch (id) {
    case kHitGpu:
        ShowGpuMenu();
        break;
    case kHitSave:
        SaveReportDialog();
        break;
    case kHitRefresh: {
        HCURSOR old = SetCursor(LoadCursorW(nullptr, IDC_WAIT));
        LoadAdapter(g_app.current);
        SetCursor(old);
        Invalidate();
        break;
    }
    case kHitClose:
        DestroyWindow(g_app.wnd);
        break;
    case kHitWatchGalaxy:
    case kHitWatchNeural:
    case kHitWatchGalaxy + 2:
    case kHitWatchGalaxy + 3:
    case kHitWatchGalaxy + 4:
    case kHitWatchGalaxy + 5:
    case kHitWatchGalaxy + 6:
    case kHitWatchLast:
        if (const AdapterInfo* a = CurrentAdapter(); a != nullptr) {
            ss::OpenWatch(*a, static_cast<ss::WatchScene>(id - kHitWatchGalaxy));
        }
        break;
    case kHitSaveBench: {
        std::vector<ss::BenchResult> results;
        {
            std::lock_guard<std::mutex> guard(g_app.bench.lock);
            results = g_app.bench.results;
        }
        const AdapterInfo* a = CurrentAdapter();
        if (a != nullptr && !results.empty()) {
            if (SaveHistory(results, a->name)) {
                std::lock_guard<std::mutex> guard(g_app.bench.lock);
                g_app.bench.saved = true;
            } else {
                MessageBoxW(g_app.wnd, L"Could not save the results.", L"ShaderScope", MB_ICONWARNING);
            }
            g_history = LoadHistory();
        }
        Invalidate();
        break;
    }
    case kHitRunBench: {
        bool running = false;
        {
            std::lock_guard<std::mutex> guard(g_app.bench.lock);
            running = g_app.bench.running;
        }
        if (running) {
            g_app.bench.cancel = true;
        } else {
            StartBenchmark();
        }
        Invalidate();
        break;
    }
    default:
        break;
    }
}

// Fits a window rectangle inside the work area (screen minus taskbar) of the monitor it is
// mostly on: shrinks it if needed and moves it fully on screen. For small screens such as
// 1366x768, where the default 860-DIP height would run under the taskbar.
RECT FitToWorkArea(RECT r) {
    MONITORINFO mi{};
    mi.cbSize = sizeof mi;
    if (!GetMonitorInfoW(MonitorFromRect(&r, MONITOR_DEFAULTTONEAREST), &mi)) {
        return r;
    }
    const RECT& wa = mi.rcWork;
    const LONG w = std::min(r.right - r.left, wa.right - wa.left);
    const LONG h = std::min(r.bottom - r.top, wa.bottom - wa.top);
    LONG x = std::clamp(r.left, wa.left, wa.right - w);
    LONG y = std::clamp(r.top, wa.top, wa.bottom - h);
    return RECT{x, y, x + w, y + h};
}

LRESULT CALLBACK WndProc(HWND wnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE:
        g_app.wnd = wnd;
        g_app.dpi = GetDpiForWindow(wnd);
        SetTimer(wnd, kSensorTimer, 1000, nullptr);
        return 0;
    case WM_SIZE:
        if (g_app.rt) {
            g_app.rt->Resize(D2D1::SizeU(LOWORD(lp), HIWORD(lp)));
        }
        Invalidate();
        return 0;
    case WM_GETMINMAXINFO: {
        auto* mm = reinterpret_cast<MINMAXINFO*>(lp);
        mm->ptMinTrackSize = {MulDiv(520, static_cast<int>(g_app.dpi), 96), MulDiv(560, static_cast<int>(g_app.dpi), 96)};
        // Never require more than the screen offers (small screens, high scaling).
        MONITORINFO mi{};
        mi.cbSize = sizeof mi;
        if (GetMonitorInfoW(MonitorFromWindow(wnd, MONITOR_DEFAULTTONEAREST), &mi)) {
            mm->ptMinTrackSize.x = std::min(mm->ptMinTrackSize.x, mi.rcWork.right - mi.rcWork.left);
            mm->ptMinTrackSize.y = std::min(mm->ptMinTrackSize.y, mi.rcWork.bottom - mi.rcWork.top);
        }
        return 0;
    }
    case WM_DPICHANGED: {
        g_app.dpi = HIWORD(wp);
        g_app.rt.Reset();
        const RECT r = FitToWorkArea(*reinterpret_cast<const RECT*>(lp));
        SetWindowPos(wnd, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT: {
        PAINTSTRUCT ps{};
        BeginPaint(wnd, &ps);
        Render();
        EndPaint(wnd, &ps);
        return 0;
    }
    case WM_TIMER:
        if (wp == kSensorTimer) {
            SampleSensors();
            const Tab* t = g_app.tabs.empty() ? nullptr : &g_app.tabs[static_cast<std::size_t>(g_app.tab)];
            if (t != nullptr && (t->kind == TabKind::Sensors || t->page == 0)) {
                Invalidate();
            }
        }
        return 0;
    case WM_BENCH_UPDATE:
        Invalidate();
        return 0;
    case WM_MOUSEMOVE: {
        const D2D1_POINT_2F pt = ToDip(lp);
        if (g_app.dragging) {
            const float track = g_app.viewH - 8.0f;
            const float thumbH = std::max(30.0f, track * g_app.viewH / std::max(g_app.contentH, 1.0f));
            const float maxScroll = std::max(0.0f, g_app.contentH - g_app.viewH);
            const float perDip = (track - thumbH) > 0 ? maxScroll / (track - thumbH) : 0.0f;
            g_app.scrollY = std::clamp(g_app.dragStartScroll + (pt.y - g_app.dragStartY) * perDip, 0.0f, maxScroll);
            Invalidate();
            return 0;
        }
        const int h = HitTest(pt.x, pt.y);
        if (h != g_app.hover) {
            g_app.hover = h;
            Invalidate();
        }
        TRACKMOUSEEVENT tme{sizeof tme, TME_LEAVE, wnd, 0};
        TrackMouseEvent(&tme);
        SetCursor(LoadCursorW(nullptr, h != kHitNone ? IDC_HAND : IDC_ARROW));
        return 0;
    }
    case WM_MOUSELEAVE:
        if (g_app.hover != kHitNone) {
            g_app.hover = kHitNone;
            Invalidate();
        }
        return 0;
    case WM_LBUTTONDOWN: {
        const D2D1_POINT_2F pt = ToDip(lp);
        if (HitTest(pt.x, pt.y) == kHitThumb) {
            g_app.dragging = true;
            g_app.dragStartY = pt.y;
            g_app.dragStartScroll = g_app.scrollY;
            SetCapture(wnd);
        }
        return 0;
    }
    case WM_LBUTTONUP: {
        if (g_app.dragging) {
            g_app.dragging = false;
            ReleaseCapture();
            Invalidate();
            return 0;
        }
        const D2D1_POINT_2F pt = ToDip(lp);
        OnClick(HitTest(pt.x, pt.y));
        return 0;
    }
    case WM_MOUSEWHEEL:
        ScrollBy(-static_cast<float>(GET_WHEEL_DELTA_WPARAM(wp)) / WHEEL_DELTA * 64.0f);
        return 0;
    case WM_KEYDOWN: {
        const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        const bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
        const int n = static_cast<int>(g_app.tabs.size());
        if (ctrl && wp == VK_TAB && n > 0) {
            SelectTab((g_app.tab + (shift ? n - 1 : 1)) % n);
        } else if (ctrl && wp == 'C') {
            CopyTab();
        } else if (wp == VK_NEXT) {
            ScrollBy(g_app.viewH * 0.9f);
        } else if (wp == VK_PRIOR) {
            ScrollBy(-g_app.viewH * 0.9f);
        } else if (wp == VK_DOWN) {
            ScrollBy(40.0f);
        } else if (wp == VK_UP) {
            ScrollBy(-40.0f);
        } else if (wp == VK_HOME) {
            ScrollBy(-1e6f);
        } else if (wp == VK_END) {
            ScrollBy(1e6f);
        } else if (wp == VK_F5) {
            OnClick(kHitRefresh);
        }
        return 0;
    }
    case WM_SETCURSOR:
        if (LOWORD(lp) == HTCLIENT) {
            return TRUE; // set in WM_MOUSEMOVE
        }
        break;
    case WM_DESTROY:
        KillTimer(wnd, kSensorTimer);
        StopBenchmark();
        ss::CloseWatch();
        PostQuitMessage(0);
        return 0;
    default:
        break;
    }
    return DefWindowProcW(wnd, msg, wp, lp);
}

// ---------------------------------------------------------------------------------------
// Entry
// ---------------------------------------------------------------------------------------
struct Options {
    std::wstring reportPath;
    std::wstring benchPath;
    std::wstring capturePath;
    int gpu = 0;
    bool includeSoftware = false;
    bool withBenchmark = false;
};

Options ParseOptions() {
    Options o;
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv == nullptr) {
        return o;
    }
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        const bool next = i + 1 < argc;
        if (a == L"--report" && next) {
            o.reportPath = argv[++i];
        } else if (a == L"--benchmark" && next) {
            o.benchPath = argv[++i];
        } else if (a == L"--capture" && next) {
            o.capturePath = argv[++i];
        } else if (a == L"--gpu" && next) {
            o.gpu = _wtoi(argv[++i]);
        } else if (a == L"--include-software") {
            o.includeSoftware = true;
        } else if (a == L"--with-benchmark") {
            o.withBenchmark = true;
        }
    }
    LocalFree(argv);
    return o;
}

// Renders every tab to <folder>\NN-<tab>.png at 1.5x scale.
int RunCapture(const std::wstring& folder, bool withBenchmark) {
    CreateDirectoryW(folder.c_str(), nullptr);
    Sleep(1100);
    SampleSensors(); // second sample for rate counters
    if (withBenchmark && CurrentAdapter() != nullptr) {
        std::atomic<bool> cancel{false};
        std::vector<ss::BenchResult> r = ss::RunBenchmarks(*CurrentAdapter(), nullptr, cancel);
        std::lock_guard<std::mutex> guard(g_app.bench.lock);
        g_app.bench.results = std::move(r);
        g_app.bench.powerLimitW = PowerLimitFor(*CurrentAdapter());
    }
    int saved = 0;
    for (int i = 0; i < static_cast<int>(g_app.tabs.size()); ++i) {
        g_app.tab = i;
        g_app.scrollY = 0;
        std::wstring name = W(g_app.tabs[static_cast<std::size_t>(i)].label);
        std::replace(name.begin(), name.end(), L' ', L'-');
        wchar_t file[MAX_PATH];
        std::swprintf(file, MAX_PATH, L"%ls\\%02d-%ls.png", folder.c_str(), i + 1, name.c_str());
        if (SaveScenePng(file, 600.0f, 820.0f, 144.0f)) {
            ++saved;
        }
    }
    int expected = static_cast<int>(g_app.tabs.size());
    if (withBenchmark && CurrentAdapter() != nullptr) {
        // The Watch window's two scenes, rendered offscreen; reasons for failures go to a text file.
        const std::pair<ss::WatchScene, const wchar_t*> scenes[] = {
            {ss::WatchScene::Galaxy, L"Watch-Galaxy"},        {ss::WatchScene::Neural, L"Watch-Neural-art"},
            {ss::WatchScene::Learn, L"Watch-AI-learns"},      {ss::WatchScene::Water, L"Watch-Water"},
            {ss::WatchScene::Sand, L"Watch-Sand"},            {ss::WatchScene::RayTracing, L"Watch-Ray-tracing"},
            {ss::WatchScene::Cloth, L"Watch-Cloth"},          {ss::WatchScene::Int8, L"Watch-INT8"}};
        std::string errors;
        for (const auto& [scene, label] : scenes) {
            // Every set-up of scenes that have several (the ray tracing places).
            for (int variant = 0; variant < ss::WatchVariants(scene); ++variant) {
                ++expected;
                wchar_t file[MAX_PATH];
                if (variant == 0) {
                    std::swprintf(file, MAX_PATH, L"%ls\\%02d-%ls.png", folder.c_str(), expected, label);
                } else {
                    std::swprintf(file, MAX_PATH, L"%ls\\%02d-%ls-place-%d.png", folder.c_str(), expected, label,
                                  variant + 1);
                }
                std::string why;
                if (ss::CaptureWatch(*CurrentAdapter(), scene, file, why, variant)) {
                    ++saved;
                } else {
                    errors += ss::Narrow(label) + " " + std::to_string(variant + 1) + ": " + why + "\n";
                }
            }
        }
        if (!errors.empty()) {
            WriteUtf8File(folder + L"\\watch-errors.txt", errors);
        }
    }
    return saved == expected ? 0 : 1;
}

} // namespace

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, LPWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const Options opt = ParseOptions();
    int code = 0;

    if (!opt.reportPath.empty()) {
        code = WriteUtf8File(opt.reportPath, BuildReport(ss::EnumerateAdapters(opt.includeSoftware), nullptr)) ? 0 : 1;
        CoUninitialize();
        return code;
    }
    if (!opt.benchPath.empty()) {
        std::string out = Header() + "\n==== Benchmark ====\n";
        bool anyOk = false;
        for (const AdapterInfo& a : ss::EnumerateAdapters(opt.includeSoftware)) {
            std::atomic<bool> cancel{false};
            const std::vector<ss::BenchResult> r = ss::RunBenchmarks(a, nullptr, cancel);
            for (const ss::BenchResult& b : r) {
                anyOk = anyOk || b.ok;
            }
            out += "\n[" + a.name + "]\n" + BenchText(r, PowerLimitFor(a));
        }
        code = WriteUtf8File(opt.benchPath, out) && anyOk ? 0 : 1;
        CoUninitialize();
        return code;
    }

    if (!g_gfx.Init()) {
        MessageBoxW(nullptr, L"Direct2D is not available.", L"ShaderScope", MB_ICONERROR);
        CoUninitialize();
        return 1;
    }
    g_app.inst = inst;
    g_app.adapters = ss::EnumerateAdapters(opt.includeSoftware);
    LoadAdapter(opt.gpu);
    if (opt.capturePath.empty()) {
        g_history = LoadHistory();
    }

    if (!opt.capturePath.empty()) {
        code = RunCapture(opt.capturePath, opt.withBenchmark);
        CoUninitialize();
        return code;
    }

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof wc;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hIconSm = wc.hIcon;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = L"ShaderScopeWindow";
    RegisterClassExW(&wc);

    const UINT dpi = GetDpiForSystem();
    HWND wnd = CreateWindowExW(0, wc.lpszClassName, L"ShaderScope " SS_VERSION_WSTRING, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT,
                               CW_USEDEFAULT, MulDiv(616, static_cast<int>(dpi), 96), MulDiv(860, static_cast<int>(dpi), 96),
                               nullptr, nullptr, inst, nullptr);
    if (wnd == nullptr) {
        CoUninitialize();
        return 1;
    }
    {
        RECT r{};
        GetWindowRect(wnd, &r);
        const RECT fit = FitToWorkArea(r);
        SetWindowPos(wnd, nullptr, fit.left, fit.top, fit.right - fit.left, fit.bottom - fit.top,
                     SWP_NOZORDER | SWP_NOACTIVATE);
    }
    const BOOL dark = TRUE;
    constexpr DWORD kUseImmersiveDarkMode = 20; // DWMWA_USE_IMMERSIVE_DARK_MODE
    DwmSetWindowAttribute(wnd, kUseImmersiveDarkMode, &dark, sizeof dark);
    ShowWindow(wnd, show);
    UpdateWindow(wnd);

    MSG m{};
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    g_app.rt.Reset();
    CoUninitialize();
    return static_cast<int>(m.wParam);
}
