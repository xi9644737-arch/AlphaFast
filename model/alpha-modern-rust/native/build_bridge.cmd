@echo off
if not defined TORCH_ROOT exit /b 2
if not defined CUDA_PATH exit /b 2
where cl >nul 2>nul || exit /b 2
cl /nologo /LD /EHsc /MD /O2 /std:c++20 /Zc:__cplusplus /I"%TORCH_ROOT%\include" /I"%TORCH_ROOT%\include\torch\csrc\api\include" /I"%CUDA_PATH%\include" /Fo:native\new.obj native\new.cpp /link /LIBPATH:"%TORCH_ROOT%\lib" /LIBPATH:"%CUDA_PATH%\lib\x64" torch.lib torch_cpu.lib c10.lib torch_cuda.lib c10_cuda.lib cuda.lib cudart.lib /OUT:native\alpha_torch_bridge.dll /IMPLIB:native\alpha_torch_bridge.lib




