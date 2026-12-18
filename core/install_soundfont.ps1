$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$root = Split-Path $PSScriptRoot -Parent
$tmp = Join-Path ([IO.Path]::GetTempPath()) ('stemtab-'+[guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
 $release = Invoke-RestMethod 'https://api.github.com/repos/FluidSynth/fluidsynth/releases/latest' -Headers @{'User-Agent'='StemTabStudio'}
 $asset = $release.assets | Where-Object { $_.name -match 'win10-x64.*\.zip$' } | Select-Object -First 1
 if (!$asset) { throw 'Archivio ufficiale Windows x64 non trovato' }
 $zip = Join-Path $tmp 'fluid.zip'
 Invoke-WebRequest -UseBasicParsing $asset.browser_download_url -OutFile $zip
 if ($asset.digest -and $asset.digest.StartsWith('sha256:')) { if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $asset.digest.Substring(7).ToLower()) { throw 'Hash FluidSynth non valido' } }
 Expand-Archive $zip (Join-Path $tmp 'fluid')
 if (!(Get-ChildItem (Join-Path $tmp 'fluid') -Recurse -Filter fluidsynth.exe)) { throw 'fluidsynth.exe non trovato' }
 $sf = Join-Path $tmp 'GeneralMIDI.sf2'
 Invoke-WebRequest -UseBasicParsing 'https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2' -OutFile $sf
 if ((Get-Item $sf).Length -lt 1000000) { throw 'SoundFont non valido' }
 $tools = Join-Path $root 'tools\fluidsynth'; $fonts = Join-Path $root 'models\soundfonts'
 New-Item -ItemType Directory -Force -Path $tools,$fonts | Out-Null
 Copy-Item (Join-Path $tmp 'fluid\*') $tools -Recurse -Force
 Copy-Item $sf (Join-Path $fonts 'GeneralMIDI.sf2') -Force
 Write-Host ('FluidSynth '+$release.tag_name+' installato; SoundFont GeneralUser GS.')
} finally { Remove-Item $tmp -Recurse -Force }
