# Run this in Windows PowerShell as Administrator.

wsl --install --no-distribution
wsl --set-default-version 2

Write-Host ""
Write-Host "If Windows asks for a reboot, restart the computer first."
Write-Host "After reboot, run:"
Write-Host "  wsl --install -d Ubuntu"
Write-Host ""
Write-Host "Then open Ubuntu once to create the Linux username/password."

