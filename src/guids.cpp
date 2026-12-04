// ShaderScope — defines every COM/DirectX/SetupAPI GUID the program uses, in exactly one
// translation unit (DEFINE_GUID + INITGUID uses selectany, so this is ODR-safe and needs
// no dxguid.lib, which lacks the newest Agility SDK interface IDs).
#include <initguid.h>

#include <windows.h>
#include <dxgi1_6.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <d3d12video.h>
#include <devguid.h>
#include <devpkey.h>
#include <pciprop.h>
#include <wincodec.h>
#include <dxgi1_6.h>
