set -eu
s=$1
app='/tmp/splat-spirula-volume/Spirula Studio.app/Contents/MacOS/spirula'
"$app" train 3dgs --data "/tmp/street-rome-petra/$s-orbit" --init-ply "/tmp/street-rome-petra/$s-decoded.ply" --num-iterations 0 --cap-max 3000000 --scene-center none --eval-mode filename --eval-align 0 --eval-lpips 0 --save-eval-images 1 --disable-viewer 1 --output-dir-prefix /tmp/street-rome-petra --output-dir-name "$s-views" > "$s-render.log" 2>&1
