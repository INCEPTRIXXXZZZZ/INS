# Downloads only optional local face assets. Review licences before use.
# Run from the IBVAP project root after resolving local TLS/certificate policy.
$ErrorActionPreference = 'Stop'
$destination = Join-Path $PSScriptRoot '..\models'
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$assets = @{
  'face_detection_yunet_2023mar.onnx' = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
  'face_recognition_sface_2021dec.onnx' = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx'
}
foreach ($asset in $assets.GetEnumerator()) {
  $target = Join-Path $destination $asset.Key
  Invoke-WebRequest -Uri $asset.Value -OutFile $target -UseBasicParsing
  if ((Get-Item $target).Length -lt 100000) { throw "Downloaded file is unexpectedly small: $($asset.Key)" }
}
Write-Host 'Optional local face models downloaded.'
