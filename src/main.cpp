// ShaderScope — GPU and DirectX feature inspector (Win32 GUI). ISO C++20.
//
// Bundles the DirectX 12 Agility SDK runtime (.\D3D12\D3D12Core.dll) so it reports the
// newest shader models (6.10+) even where the Windows built-in runtime stops at 6.8.
//
// Command line:
//   ShaderScope.exe                      open the window
//   ShaderScope.exe --report <file>      write a text report of every GPU and exit
//   ShaderScope.exe --capture <folder>   save a PNG of every tab and exit
//   --gpu <n>                            start on adapter n (0 = first)
//   --include-software                   also list the WARP software adapter

#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <dwmapi.h>
#include <objbase.h>
#include <shellapi.h>
#include <uxtheme.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "capture.h"
#include "gpu_info.h"
#include "sensors.h"
#include "version.h"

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

constexpr int kIdTabs = 100;
constexpr int kIdList = 101;
constexpr int kIdGpu = 102;
constexpr int kIdSave = 103;
constexpr int kIdRefresh = 104;
constexpr int kIdClose = 105;
constexpr UINT_PTR kSensorTimer = 1;

constexpr COLORREF kHeaderTop = RGB(0x1B, 0x1F, 0x27);
constexpr COLORREF kHeaderBottom = RGB(0x10, 0x13, 0x19);
constexpr COLORREF kAccent = RGB(0x3D, 0xB8, 0xFF);
constexpr COLORREF kGood = RGB(0x1E, 0x8E, 0x3E);
constexpr COLORREF kBad = RGB(0xB0, 0x3A, 0x2E);
constexpr COLORREF kMuted = RGB(0x80, 0x80, 0x80);

struct Options {
    std::wstring reportPath;
    std::wstring capturePath;
    int gpu = 0;
    bool includeSoftware = false;
};

struct SensorStats {
    double min = 0;
    double max = 0;
    bool seen = false;
};

struct App {
    HINSTANCE inst = nullptr;
    HWND wnd = nullptr;
    HWND tabs = nullptr;
    HWND list = nullptr;
    HWND gpuCombo = nullptr;
    HWND saveBtn = nullptr;
    HWND refreshBtn = nullptr;
    HWND closeBtn = nullptr;
    HFONT font = nullptr;
    HFONT titleFont = nullptr;
    HFONT subFont = nullptr;
    UINT dpi = 96;

    std::vector<AdapterInfo> adapters;
    int current = 0;
    std::vector<Page> pages;     // static pages for the current adapter
    std::unique_ptr<ss::Sensors> sensors;
    std::map<std::string, SensorStats> stats;
    std::vector<ss::SensorValue> lastSensors;
    int sensorsTab = -1;
    bool sensorsSampled = false;
};

App g_app;

int Scale(int v) { return MulDiv(v, static_cast<int>(g_app.dpi), 96); }

std::wstring W(const std::string& s) { return ss::Widen(s); }

// ---------------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------------
Options ParseOptions() {
    Options o;
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv == nullptr) {
        return o;
    }
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        const bool hasNext = i + 1 < argc;
        if (a == L"--report" && hasNext) {
            o.reportPath = argv[++i];
        } else if (a == L"--capture" && hasNext) {
            o.capturePath = argv[++i];
        } else if (a == L"--gpu" && hasNext) {
            o.gpu = _wtoi(argv[++i]);
        } else if (a == L"--include-software") {
            o.includeSoftware = true;
        }
    }
    LocalFree(argv);
    return o;
}

// ---------------------------------------------------------------------------------------
// Fonts and layout
// ---------------------------------------------------------------------------------------
HFONT MakeFont(int points, int weight) {
    return CreateFontW(-MulDiv(points, static_cast<int>(g_app.dpi), 72), 0, 0, 0, weight, FALSE,
                       FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
}

void CreateFonts() {
    for (HFONT* f : {&g_app.font, &g_app.titleFont, &g_app.subFont}) {
        if (*f != nullptr) {
            DeleteObject(*f);
        }
    }
    g_app.font = MakeFont(9, FW_NORMAL);
    g_app.titleFont = MakeFont(15, FW_SEMIBOLD);
    g_app.subFont = MakeFont(9, FW_NORMAL);
    for (HWND h : {g_app.tabs, g_app.list, g_app.gpuCombo, g_app.saveBtn, g_app.refreshBtn,
                   g_app.closeBtn}) {
        if (h != nullptr) {
            SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.font), TRUE);
        }
    }
}

int HeaderHeight() { return Scale(64); }
int FooterHeight() { return Scale(44); }

void Layout() {
    RECT rc{};
    GetClientRect(g_app.wnd, &rc);
    const int pad = Scale(8);
    const int top = HeaderHeight() + pad;
    const int footer = FooterHeight();
    const int w = rc.right - rc.left;
    const int h = rc.bottom - rc.top;

    MoveWindow(g_app.tabs, pad, top, w - 2 * pad, h - top - footer, TRUE);
    RECT inner{0, 0, w - 2 * pad, h - top - footer};
    TabCtrl_AdjustRect(g_app.tabs, FALSE, &inner);
    MoveWindow(g_app.list, pad + inner.left, top + inner.top, inner.right - inner.left,
               inner.bottom - inner.top, TRUE);

    const int btnW = Scale(92);
    const int btnH = Scale(26);
    const int y = h - footer + (footer - btnH) / 2;
    MoveWindow(g_app.closeBtn, w - pad - btnW, y, btnW, btnH, TRUE);
    MoveWindow(g_app.refreshBtn, w - pad - 2 * btnW - Scale(6), y, btnW, btnH, TRUE);
    MoveWindow(g_app.saveBtn, w - pad - 3 * btnW - Scale(12), y, btnW, btnH, TRUE);
    const int comboW = std::max(Scale(120), w - 2 * pad - 3 * btnW - Scale(24));
    MoveWindow(g_app.gpuCombo, pad, y, comboW, Scale(300), TRUE);

    RECT header{0, 0, w, HeaderHeight()};
    InvalidateRect(g_app.wnd, &header, FALSE);
}

// ---------------------------------------------------------------------------------------
// List view
// ---------------------------------------------------------------------------------------
void SetColumns(bool sensors) {
    while (ListView_DeleteColumn(g_app.list, 0)) {
    }
    RECT rc{};
    GetClientRect(g_app.list, &rc);
    const int w = std::max<int>(rc.right - rc.left - GetSystemMetrics(SM_CXVSCROLL), Scale(300));
    struct Col {
        const wchar_t* title;
        int width;
    };
    std::vector<Col> cols;
    if (sensors) {
        cols = {{L"Sensor", w * 46 / 100}, {L"Current", w * 18 / 100}, {L"Min", w * 18 / 100},
                {L"Max", w * 18 / 100}};
    } else {
        cols = {{L"Feature", w * 58 / 100}, {L"Value", w * 42 / 100}};
    }
    for (int i = 0; i < static_cast<int>(cols.size()); ++i) {
        LVCOLUMNW c{};
        c.mask = LVCF_TEXT | LVCF_WIDTH;
        c.pszText = const_cast<wchar_t*>(cols[static_cast<std::size_t>(i)].title);
        c.cx = cols[static_cast<std::size_t>(i)].width;
        ListView_InsertColumn(g_app.list, i, &c);
    }
}

void AddGroup(int id, const std::string& title) {
    std::wstring t = W(title);
    LVGROUP g{};
    g.cbSize = sizeof g;
    g.mask = LVGF_HEADER | LVGF_GROUPID | LVGF_STATE;
    g.pszHeader = t.data();
    g.iGroupId = id;
    g.stateMask = LVGS_COLLAPSIBLE;
    g.state = LVGS_COLLAPSIBLE;
    ListView_InsertGroup(g_app.list, -1, &g);
}

int AddItem(int group, const std::string& name) {
    std::wstring n = W(name);
    LVITEMW it{};
    it.mask = LVIF_TEXT | LVIF_GROUPID;
    it.iItem = ListView_GetItemCount(g_app.list);
    it.iGroupId = group;
    it.pszText = n.data();
    return ListView_InsertItem(g_app.list, &it);
}

void SetCell(int item, int col, const std::string& text) {
    std::wstring t = W(text);
    ListView_SetItemText(g_app.list, item, col, t.data());
}

// Value column as wide as its longest entry (30-55% of the list), feature column gets the rest.
void FitColumns() {
    RECT rc{};
    GetClientRect(g_app.list, &rc);
    const int total = std::max<int>(rc.right - rc.left - GetSystemMetrics(SM_CXVSCROLL), Scale(300));
    ListView_SetColumnWidth(g_app.list, 1, LVSCW_AUTOSIZE_USEHEADER);
    const int value = std::clamp(ListView_GetColumnWidth(g_app.list, 1) + Scale(12), total * 30 / 100,
                                 total * 55 / 100);
    ListView_SetColumnWidth(g_app.list, 1, value);
    ListView_SetColumnWidth(g_app.list, 0, total - value);
}

void ShowStaticPage(const Page& page) {
    SetColumns(false);
    int gid = 1;
    for (const ss::Section& sec : page.sections) {
        AddGroup(gid, sec.title);
        for (const ss::Row& row : sec.rows) {
            const int i = AddItem(gid, row.name);
            SetCell(i, 1, row.value);
        }
        ++gid;
    }
    FitColumns();
}

std::string FormatSensor(double v, const ss::SensorValue& s) { return ss::Fixed(v, s.decimals, s.unit); }

void UpdateSensorItems(bool rebuild) {
    if (rebuild) {
        ListView_DeleteAllItems(g_app.list);
        ListView_RemoveAllGroups(g_app.list);
        SetColumns(true);
        AddGroup(1, "Live sensors (updated every second)");
    }
    for (std::size_t i = 0; i < g_app.lastSensors.size(); ++i) {
        const ss::SensorValue& s = g_app.lastSensors[i];
        const SensorStats& st = g_app.stats[s.name];
        int item = static_cast<int>(i);
        if (rebuild || item >= ListView_GetItemCount(g_app.list)) {
            item = AddItem(1, s.name);
        }
        SetCell(item, 1, FormatSensor(s.value, s));
        SetCell(item, 2, FormatSensor(st.min, s));
        SetCell(item, 3, FormatSensor(st.max, s));
    }
    if (g_app.lastSensors.empty() && rebuild) {
        const int item = AddItem(1, "Sensors");
        SetCell(item, 1, g_app.sensorsSampled ? "Not available for this adapter" : "Waiting for data...");
    }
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

void ShowTab(int index) {
    SendMessageW(g_app.list, WM_SETREDRAW, FALSE, 0);
    ListView_DeleteAllItems(g_app.list);
    ListView_RemoveAllGroups(g_app.list);
    if (index == g_app.sensorsTab) {
        UpdateSensorItems(true);
    } else {
        const int pageIndex = index > g_app.sensorsTab ? index - 1 : index;
        if (pageIndex >= 0 && pageIndex < static_cast<int>(g_app.pages.size())) {
            ShowStaticPage(g_app.pages[static_cast<std::size_t>(pageIndex)]);
        }
    }
    SendMessageW(g_app.list, WM_SETREDRAW, TRUE, 0);
    InvalidateRect(g_app.list, nullptr, TRUE);
}

void RebuildTabs() {
    TabCtrl_DeleteAllItems(g_app.tabs);
    // Tab order: Graphics Card, Sensors, then the remaining static pages.
    std::vector<std::wstring> titles;
    for (std::size_t i = 0; i < g_app.pages.size(); ++i) {
        titles.push_back(W(g_app.pages[i].title));
        if (i == 0) {
            titles.push_back(L"Sensors");
        }
    }
    g_app.sensorsTab = 1;
    for (int i = 0; i < static_cast<int>(titles.size()); ++i) {
        TCITEMW t{};
        t.mask = TCIF_TEXT;
        t.pszText = titles[static_cast<std::size_t>(i)].data();
        TabCtrl_InsertItem(g_app.tabs, i, &t);
    }
}

void LoadAdapter(int index) {
    if (g_app.adapters.empty()) {
        g_app.pages = {Page{"Graphics Card", {ss::Section{"Graphics", {{"Adapters", "No GPU found"}}}}}};
        RebuildTabs();
        ShowTab(0);
        return;
    }
    index = std::clamp(index, 0, static_cast<int>(g_app.adapters.size()) - 1);
    g_app.current = index;
    HCURSOR old = SetCursor(LoadCursorW(nullptr, IDC_WAIT));
    const AdapterInfo& a = g_app.adapters[static_cast<std::size_t>(index)];
    g_app.pages = ss::CollectPages(a);
    g_app.sensors = std::make_unique<ss::Sensors>(a);
    g_app.stats.clear();
    g_app.lastSensors.clear();
    g_app.sensorsSampled = false;
    SampleSensors();
    const int sel = std::max(0, TabCtrl_GetCurSel(g_app.tabs));
    RebuildTabs();
    TabCtrl_SetCurSel(g_app.tabs, std::min(sel, TabCtrl_GetItemCount(g_app.tabs) - 1));
    ShowTab(TabCtrl_GetCurSel(g_app.tabs));
    SetCursor(old);
    RECT header{0, 0, 10000, HeaderHeight()};
    InvalidateRect(g_app.wnd, &header, FALSE);
}

// ---------------------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------------------
std::string BuildReport(const std::vector<AdapterInfo>& adapters) {
    std::string out = "ShaderScope " SS_VERSION_STRING " - GPU and DirectX feature report\n";
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char date[64];
    std::snprintf(date, sizeof date, "Generated: %04u-%02u-%02u %02u:%02u\n", st.wYear, st.wMonth, st.wDay,
                  st.wHour, st.wMinute);
    out += date;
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
        out += ss::RenderReport("\n######## GPU " + std::to_string(i) + ": " + adapters[i].name +
                                    " ########\n",
                                pages);
    }
    return out;
}

bool WriteUtf8File(const std::wstring& path, const std::string& text) {
    HANDLE f = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        return false;
    }
    DWORD written = 0;
    const bool ok = WriteFile(f, text.data(), static_cast<DWORD>(text.size()), &written, nullptr) &&
                    written == text.size();
    CloseHandle(f);
    return ok;
}

void SaveReportDialog() {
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
    HCURSOR old = SetCursor(LoadCursorW(nullptr, IDC_WAIT));
    std::vector<AdapterInfo> one{g_app.adapters.empty() ? AdapterInfo{}
                                                        : g_app.adapters[static_cast<std::size_t>(g_app.current)]};
    const bool ok = !g_app.adapters.empty() && WriteUtf8File(file, BuildReport(one));
    SetCursor(old);
    MessageBoxW(g_app.wnd, ok ? L"Report saved." : L"Could not save the report.", L"ShaderScope",
                ok ? MB_ICONINFORMATION : MB_ICONWARNING);
}

void CopySelection() {
    std::wstring text;
    const int cols = Header_GetItemCount(ListView_GetHeader(g_app.list));
    for (int i = ListView_GetNextItem(g_app.list, -1, LVNI_SELECTED); i >= 0;
         i = ListView_GetNextItem(g_app.list, i, LVNI_SELECTED)) {
        for (int c = 0; c < cols; ++c) {
            wchar_t buf[512] = {};
            ListView_GetItemText(g_app.list, i, c, buf, 512);
            text += buf;
            text += c + 1 < cols ? L"\t" : L"\r\n";
        }
    }
    if (text.empty() || !OpenClipboard(g_app.wnd)) {
        return;
    }
    EmptyClipboard();
    const SIZE_T bytes = (text.size() + 1) * sizeof(wchar_t);
    HGLOBAL mem = GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (mem != nullptr) {
        std::memcpy(GlobalLock(mem), text.c_str(), bytes);
        GlobalUnlock(mem);
        if (SetClipboardData(CF_UNICODETEXT, mem) == nullptr) {
            GlobalFree(mem);
        }
    }
    CloseClipboard();
}

// ---------------------------------------------------------------------------------------
// Painting
// ---------------------------------------------------------------------------------------
COLORREF VendorColor(unsigned vendor) {
    switch (vendor) {
    case 0x10DE: return RGB(0x76, 0xB9, 0x00);
    case 0x1002:
    case 0x1022: return RGB(0xED, 0x1C, 0x24);
    case 0x8086: return RGB(0x00, 0x71, 0xC5);
    default: return RGB(0x70, 0x70, 0x70);
    }
}

void PaintHeader(HDC dc, const RECT& client) {
    RECT hr{0, 0, client.right, HeaderHeight()};
    // 16-bit colour channels for GradientFill (avoids GetRValue's narrowing casts).
    const auto ch = [](COLORREF c, int shift) { return static_cast<COLOR16>(((c >> shift) & 0xFFu) << 8); };
    TRIVERTEX v[2] = {
        {0, 0, ch(kHeaderTop, 0), ch(kHeaderTop, 8), ch(kHeaderTop, 16), 0xFF00},
        {hr.right, hr.bottom, ch(kHeaderBottom, 0), ch(kHeaderBottom, 8), ch(kHeaderBottom, 16), 0xFF00},
    };
    GRADIENT_RECT gr{0, 1};
    GradientFill(dc, v, 2, &gr, 1, GRADIENT_FILL_RECT_V);

    // Accent line.
    RECT line{0, hr.bottom - Scale(3), hr.right, hr.bottom};
    HBRUSH accent = CreateSolidBrush(g_app.adapters.empty() ? kAccent
                                     : VendorColor(g_app.adapters[static_cast<std::size_t>(g_app.current)].vendorId));
    FillRect(dc, &line, accent);
    DeleteObject(accent);

    // Logo: a lens ring.
    const int cx = Scale(30);
    const int cy = Scale(30);
    const int r = Scale(15);
    HPEN ring = CreatePen(PS_SOLID, Scale(4), kAccent);
    HGDIOBJ oldPen = SelectObject(dc, ring);
    HGDIOBJ oldBrush = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Ellipse(dc, cx - r, cy - r, cx + r, cy + r);
    HPEN handle = CreatePen(PS_SOLID, Scale(5), kAccent);
    SelectObject(dc, handle);
    MoveToEx(dc, cx + r * 7 / 10, cy + r * 7 / 10, nullptr);
    LineTo(dc, cx + r + Scale(7), cy + r + Scale(7));
    SelectObject(dc, oldPen);
    SelectObject(dc, oldBrush);
    DeleteObject(ring);
    DeleteObject(handle);

    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(0xFF, 0xFF, 0xFF));
    HGDIOBJ oldFont = SelectObject(dc, g_app.titleFont);
    RECT t{Scale(60), Scale(8), hr.right - Scale(150), Scale(36)};
    DrawTextW(dc, L"ShaderScope", -1, &t, DT_LEFT | DT_SINGLELINE | DT_VCENTER);
    SelectObject(dc, g_app.subFont);
    SetTextColor(dc, RGB(0xB8, 0xC2, 0xD0));
    RECT s{Scale(61), Scale(36), hr.right - Scale(150), Scale(56)};
    const std::wstring sub =
        g_app.adapters.empty()
            ? L"GPU & DirectX feature inspector"
            : W(g_app.adapters[static_cast<std::size_t>(g_app.current)].name) + L"  \x2022  v" SS_VERSION_WSTRING;
    DrawTextW(dc, sub.c_str(), -1, &s, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);

    // Vendor badge.
    if (!g_app.adapters.empty()) {
        const AdapterInfo& a = g_app.adapters[static_cast<std::size_t>(g_app.current)];
        const std::wstring vendor = W(ss::VendorName(a.vendorId));
        RECT b{hr.right - Scale(120), Scale(18), hr.right - Scale(14), Scale(44)};
        HBRUSH vb = CreateSolidBrush(VendorColor(a.vendorId));
        HGDIOBJ ob = SelectObject(dc, vb);
        HGDIOBJ op = SelectObject(dc, GetStockObject(NULL_PEN));
        RoundRect(dc, b.left, b.top, b.right, b.bottom, Scale(8), Scale(8));
        SelectObject(dc, ob);
        SelectObject(dc, op);
        DeleteObject(vb);
        SetTextColor(dc, RGB(0xFF, 0xFF, 0xFF));
        SelectObject(dc, g_app.font);
        DrawTextW(dc, vendor.c_str(), -1, &b, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
    }
    SelectObject(dc, oldFont);
}

void OnPaint() {
    PAINTSTRUCT ps{};
    HDC dc = BeginPaint(g_app.wnd, &ps);
    RECT client{};
    GetClientRect(g_app.wnd, &client);
    // Double-buffer the header to avoid flicker.
    HDC mem = CreateCompatibleDC(dc);
    HBITMAP bmp = CreateCompatibleBitmap(dc, client.right, HeaderHeight());
    HGDIOBJ old = SelectObject(mem, bmp);
    PaintHeader(mem, client);
    BitBlt(dc, 0, 0, client.right, HeaderHeight(), mem, 0, 0, SRCCOPY);
    SelectObject(mem, old);
    DeleteObject(bmp);
    DeleteDC(mem);
    RECT rest{0, HeaderHeight(), client.right, client.bottom};
    FillRect(dc, &rest, GetSysColorBrush(COLOR_BTNFACE));
    EndPaint(g_app.wnd, &ps);
}

// Colour "Yes / Supported / Tier n" green and "No / Not supported" red in the value column.
LRESULT OnListCustomDraw(NMLVCUSTOMDRAW* cd) {
    switch (cd->nmcd.dwDrawStage) {
    case CDDS_PREPAINT:
        return CDRF_NOTIFYITEMDRAW;
    case CDDS_ITEMPREPAINT:
        return CDRF_NOTIFYSUBITEMDRAW;
    case CDDS_ITEMPREPAINT | CDDS_SUBITEM: {
        cd->clrText = GetSysColor(COLOR_WINDOWTEXT);
        if (cd->iSubItem == 1 && TabCtrl_GetCurSel(g_app.tabs) != g_app.sensorsTab) {
            wchar_t buf[128] = {};
            ListView_GetItemText(g_app.list, static_cast<int>(cd->nmcd.dwItemSpec), 1, buf, 128);
            const std::wstring v = buf;
            if (v == L"Yes" || v == L"Supported" || v == L"Enabled" || v == L"On" ||
                v.rfind(L"Supported", 0) == 0 || v.rfind(L"Tier ", 0) == 0 || v.rfind(L"Up to", 0) == 0 ||
                v.rfind(L"DirectX 12 Ultimate", 0) == 0) {
                cd->clrText = kGood;
            } else if (v == L"No" || v == L"Not supported" || v == L"Disabled") {
                cd->clrText = kBad;
            } else if (v == L"Not reported") {
                cd->clrText = kMuted;
            }
        }
        return CDRF_DODEFAULT;
    }
    default:
        return CDRF_DODEFAULT;
    }
}

// ---------------------------------------------------------------------------------------
// Window procedure
// ---------------------------------------------------------------------------------------
void CreateChildren(HWND wnd) {
    g_app.tabs = CreateWindowExW(0, WC_TABCONTROLW, L"", WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | TCS_MULTILINE,
                                 0, 0, 0, 0, wnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdTabs)),
                                 g_app.inst, nullptr);
    g_app.list = CreateWindowExW(0, WC_LISTVIEWW, L"",
                                 WS_CHILD | WS_VISIBLE | WS_TABSTOP | LVS_REPORT | LVS_SHOWSELALWAYS,
                                 0, 0, 0, 0, wnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdList)),
                                 g_app.inst, nullptr);
    ListView_SetExtendedListViewStyle(g_app.list, LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER | LVS_EX_LABELTIP);
    SetWindowTheme(g_app.list, L"Explorer", nullptr);
    ListView_EnableGroupView(g_app.list, TRUE);
    SetWindowPos(g_app.list, HWND_TOP, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);

    g_app.gpuCombo = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST,
                                     0, 0, 0, 0, wnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdGpu)),
                                     g_app.inst, nullptr);
    const auto button = [&](const wchar_t* text, int id) {
        return CreateWindowExW(0, WC_BUTTONW, text, WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON, 0, 0, 0, 0,
                               wnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), g_app.inst, nullptr);
    };
    g_app.saveBtn = button(L"Save Report", kIdSave);
    g_app.refreshBtn = button(L"Refresh", kIdRefresh);
    g_app.closeBtn = button(L"Close", kIdClose);
    CreateFonts();

    for (const AdapterInfo& a : g_app.adapters) {
        const std::wstring n = W(a.name);
        SendMessageW(g_app.gpuCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(n.c_str()));
    }
    if (g_app.adapters.empty()) {
        SendMessageW(g_app.gpuCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"No GPU found"));
    }
}

LRESULT CALLBACK WndProc(HWND wnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE:
        g_app.wnd = wnd;
        g_app.dpi = GetDpiForWindow(wnd);
        CreateChildren(wnd);
        Layout();
        SendMessageW(g_app.gpuCombo, CB_SETCURSEL, static_cast<WPARAM>(g_app.current), 0);
        LoadAdapter(g_app.current);
        SetTimer(wnd, kSensorTimer, 1000, nullptr);
        return 0;
    case WM_SIZE:
        Layout();
        if (TabCtrl_GetCurSel(g_app.tabs) >= 0) {
            ShowTab(TabCtrl_GetCurSel(g_app.tabs));
        }
        return 0;
    case WM_GETMINMAXINFO: {
        auto* mm = reinterpret_cast<MINMAXINFO*>(lp);
        mm->ptMinTrackSize = {Scale(460), Scale(480)};
        return 0;
    }
    case WM_DPICHANGED: {
        g_app.dpi = HIWORD(wp);
        CreateFonts();
        const RECT* r = reinterpret_cast<const RECT*>(lp);
        SetWindowPos(wnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                     SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT:
        OnPaint();
        return 0;
    case WM_TIMER:
        if (wp == kSensorTimer) {
            SampleSensors();
            if (TabCtrl_GetCurSel(g_app.tabs) == g_app.sensorsTab) {
                const bool rebuild = ListView_GetItemCount(g_app.list) != static_cast<int>(g_app.lastSensors.size());
                UpdateSensorItems(rebuild);
            }
        }
        return 0;
    case WM_NOTIFY: {
        const auto* hdr = reinterpret_cast<const NMHDR*>(lp);
        if (hdr->idFrom == kIdTabs && hdr->code == TCN_SELCHANGE) {
            ShowTab(TabCtrl_GetCurSel(g_app.tabs));
            return 0;
        }
        if (hdr->idFrom == kIdList && hdr->code == NM_CUSTOMDRAW) {
            return OnListCustomDraw(reinterpret_cast<NMLVCUSTOMDRAW*>(lp));
        }
        if (hdr->idFrom == kIdList && hdr->code == LVN_KEYDOWN) {
            const auto* kd = reinterpret_cast<const NMLVKEYDOWN*>(lp);
            if (kd->wVKey == 'C' && (GetKeyState(VK_CONTROL) & 0x8000) != 0) {
                CopySelection();
            } else if (kd->wVKey == 'A' && (GetKeyState(VK_CONTROL) & 0x8000) != 0) {
                ListView_SetItemState(g_app.list, -1, LVIS_SELECTED, LVIS_SELECTED);
            }
        }
        return 0;
    }
    case WM_COMMAND:
        switch (LOWORD(wp)) {
        case kIdGpu:
            if (HIWORD(wp) == CBN_SELCHANGE) {
                LoadAdapter(static_cast<int>(SendMessageW(g_app.gpuCombo, CB_GETCURSEL, 0, 0)));
            }
            return 0;
        case kIdSave:
            SaveReportDialog();
            return 0;
        case kIdRefresh:
            LoadAdapter(g_app.current);
            return 0;
        case kIdClose:
            DestroyWindow(wnd);
            return 0;
        default:
            break;
        }
        break;
    case WM_DESTROY:
        KillTimer(wnd, kSensorTimer);
        PostQuitMessage(0);
        return 0;
    default:
        break;
    }
    return DefWindowProcW(wnd, msg, wp, lp);
}

void PumpFor(DWORD ms) {
    const ULONGLONG end = GetTickCount64() + ms;
    MSG m{};
    while (GetTickCount64() < end) {
        while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&m);
            DispatchMessageW(&m);
        }
        Sleep(15);
    }
}

// Saves NN-<tab>.png for every tab, then closes. Used for README screenshots and CI.
int RunCapture(const std::wstring& folder) {
    CreateDirectoryW(folder.c_str(), nullptr);
    PumpFor(1500); // let sensors collect two samples
    int saved = 0;
    const int count = TabCtrl_GetItemCount(g_app.tabs);
    for (int i = 0; i < count; ++i) {
        TabCtrl_SetCurSel(g_app.tabs, i);
        ShowTab(i);
        PumpFor(300);
        wchar_t title[64] = {};
        TCITEMW t{};
        t.mask = TCIF_TEXT;
        t.pszText = title;
        t.cchTextMax = 64;
        TabCtrl_GetItem(g_app.tabs, i, &t);
        std::wstring name = title;
        std::replace(name.begin(), name.end(), L' ', L'-');
        wchar_t file[MAX_PATH];
        std::swprintf(file, MAX_PATH, L"%ls\\%02d-%ls.png", folder.c_str(), i + 1, name.c_str());
        if (ss::SaveWindowPng(g_app.wnd, file)) {
            ++saved;
        }
    }
    DestroyWindow(g_app.wnd);
    return saved == count ? 0 : 1;
}

} // namespace

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, LPWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const Options opt = ParseOptions();

    if (!opt.reportPath.empty()) {
        const std::string report = BuildReport(ss::EnumerateAdapters(opt.includeSoftware));
        const bool ok = WriteUtf8File(opt.reportPath, report);
        CoUninitialize();
        return ok ? 0 : 1;
    }

    INITCOMMONCONTROLSEX icc{sizeof icc, ICC_TAB_CLASSES | ICC_LISTVIEW_CLASSES | ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&icc);

    g_app.inst = inst;
    g_app.adapters = ss::EnumerateAdapters(opt.includeSoftware);
    g_app.current = std::clamp(opt.gpu, 0, std::max(0, static_cast<int>(g_app.adapters.size()) - 1));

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
    HWND wnd = CreateWindowExW(0, wc.lpszClassName, L"ShaderScope " SS_VERSION_WSTRING,
                               WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT,
                               MulDiv(560, static_cast<int>(dpi), 96), MulDiv(760, static_cast<int>(dpi), 96),
                               nullptr, nullptr, inst, nullptr);
    if (wnd == nullptr) {
        CoUninitialize();
        return 1;
    }
    const BOOL dark = TRUE;
    constexpr DWORD kUseImmersiveDarkMode = 20; // DWMWA_USE_IMMERSIVE_DARK_MODE
    DwmSetWindowAttribute(wnd, kUseImmersiveDarkMode, &dark, sizeof dark);
    ShowWindow(wnd, opt.capturePath.empty() ? show : SW_SHOWNORMAL);
    UpdateWindow(wnd);

    int code = 0;
    if (!opt.capturePath.empty()) {
        code = RunCapture(opt.capturePath);
    }
    MSG m{};
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    CoUninitialize();
    return code != 0 ? code : static_cast<int>(m.wParam);
}
