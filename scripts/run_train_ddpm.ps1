$env:TRITON_DEFAULT_FP_FUSION="1"; $env:PYTHONWARNINGS="ignore"
Set-Location C:\Users\user\Desktop\genai
foreach ($s in 0,1,2,3) { .\.venv\Scripts\python.exe scripts\train_ddpm.py --seed $s *>> logs\train_ddpm_s$s.out }
