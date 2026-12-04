param([int]$Scale = 2)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$figureFolder = Join-Path $PSScriptRoot 'figures'
foreach ($figureStem in @('recall_at_10', 'reference_rank_heatmap')) {
    $scenePath = Join-Path $figureFolder ($figureStem + '.scene.json')
    $scene = Get-Content -LiteralPath $scenePath -Raw -Encoding UTF8 | ConvertFrom-Json
    $bitmap = New-Object System.Drawing.Bitmap ([int]($scene.width * $Scale)), ([int]($scene.height * $Scale))
    $bitmap.SetResolution(350, 350)
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.Clear([System.Drawing.Color]::White)
    $graphics.ScaleTransform($Scale, $Scale)
    $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $graphics.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    foreach ($item in $scene.items) {
        $color = [System.Drawing.ColorTranslator]::FromHtml($item.color)
        $brush = New-Object System.Drawing.SolidBrush $color
        if ($item.kind -eq 'rect') {
            $graphics.FillRectangle($brush, [single]$item.x, [single]$item.y, [single]$item.width, [single]$item.height)
            if ($item.stroke) {
                $strokeColor = [System.Drawing.ColorTranslator]::FromHtml($item.stroke)
                $pen = New-Object System.Drawing.Pen $strokeColor, ([single]$item.linewidth)
                $graphics.DrawRectangle($pen, [single]$item.x, [single]$item.y, [single]$item.width, [single]$item.height)
                $pen.Dispose()
            }
        } elseif ($item.kind -eq 'line') {
            $pen = New-Object System.Drawing.Pen $color, ([single]$item.linewidth)
            $graphics.DrawLine($pen, [single]$item.x, [single]$item.y, [single]$item.x2, [single]$item.y2)
            $pen.Dispose()
        } else {
            $fontStyle = [System.Drawing.FontStyle]::Regular
            if ($item.bold) { $fontStyle = [System.Drawing.FontStyle]::Bold }
            $font = New-Object System.Drawing.Font 'Arial', ([single]$item.size), $fontStyle, ([System.Drawing.GraphicsUnit]::Pixel)
            $format = New-Object System.Drawing.StringFormat
            $format.LineAlignment = [System.Drawing.StringAlignment]::Center
            if ($item.anchor -eq 'middle') { $format.Alignment = [System.Drawing.StringAlignment]::Center }
            elseif ($item.anchor -eq 'end') { $format.Alignment = [System.Drawing.StringAlignment]::Far }
            $position = New-Object System.Drawing.PointF ([single]$item.x), ([single]$item.y)
            $graphics.DrawString([string]$item.text, $font, $brush, $position, $format)
            $format.Dispose()
            $font.Dispose()
        }
        $brush.Dispose()
    }
    $outputPath = Join-Path $figureFolder ($figureStem + '.png')
    $bitmap.Save($outputPath, [System.Drawing.Imaging.ImageFormat]::Png)
    $graphics.Dispose()
    $bitmap.Dispose()
    Write-Output $outputPath
}
