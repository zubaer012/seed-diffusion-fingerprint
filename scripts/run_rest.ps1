# Everything after DDPM training: sampling, attribution classifiers (3 seeds), spectral baseline,
# generator checks, summary. Waits for the last DDPM to finish. Safe to re-run: finished outputs are skipped.
$env:TRITON_DEFAULT_FP_FUSION = "1"; $env:PYTHONWARNINGS = "ignore"
Set-Location C:\Users\user\Desktop\genai
$py = ".\.venv\Scripts\python.exe"
$log = "logs\run_rest.out"
while (-not (Test-Path checkpoints\ddpm_s3\step80000.pt)) { Start-Sleep 60 }
"start $(Get-Date)" | Out-File -Append $log
# GAN positive control and real-image negative control (sharing the GPU with DDPM training was too slow on Windows)
foreach ($s in 0, 1, 2, 3) { if (-not (Test-Path "samples\gan_shared_s$s.npy")) { & $py scripts\train_dcgan.py --seed $s *>> $log } }
foreach ($c in "gan_sep", "gan_shared", "real_split") {
    foreach ($k in 0, 1, 2) { & $py scripts\classify.py --cond $c --seed $k *>> $log }
    & $py scripts\spectral.py --cond $c *>> $log
}
& $py scripts\gen_checks.py --cond gan_shared *>> $log
& $py scripts\summarize.py *>> $log
# Main comparison first (A1), then A2 (eta), A3 (raw weights), then checkpoint age.
$conds = @("sep_eta0_ema_80k", "shared_eta0_ema_80k", "sep_eta1_ema_80k", "shared_eta1_ema_80k",
           "sep_eta0_raw_80k", "shared_eta0_raw_80k", "shared_eta0_ema_20k", "shared_eta0_ema_40k",
           "sep_eta0_ema_20k", "sep_eta0_ema_40k")
foreach ($c in $conds) {
    & $py scripts\sample_ddpm.py --cond $c *>> $log
    foreach ($k in 0, 1, 2) { & $py scripts\classify.py --cond "ddpm_$c" --seed $k *>> $log }
    & $py scripts\spectral.py --cond "ddpm_$c" *>> $log
    if ($c -eq "sep_eta0_ema_80k") { & $py scripts\gen_checks.py --cond "ddpm_$c" --fid *>> $log }
    elseif ($c -like "shared*") { & $py scripts\gen_checks.py --cond "ddpm_$c" *>> $log }
    & $py scripts\summarize.py *>> $log
}
"done $(Get-Date)" | Out-File -Append $log
