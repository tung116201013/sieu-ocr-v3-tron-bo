# Hướng Dẫn Tích Hợp Flash OCR v4.3 (`flash_v4.3_int8.onnx`) Vào Web / Node

Gói model đã xuất sẵn tại repo `tung116201013/sieu-ocr-v3-tron-bo` (và bản sao trên Google Drive 5 TB `antigravity/03-flash-models/`):

- **Model ONNX (dùng trực tiếp trên `onnxruntime-web` / `onnxruntime-node`):** [`05-models/flash_v4.3_int8.onnx`](../05-models/flash_v4.3_int8.onnx) (`6.56 MB`, opset 17)
- **Từ điển (270 dòng, dòng 0 là `<blank>`):** [`05-models/flash_v4.3_vocab.txt`](../05-models/flash_v4.3_vocab.txt)
- **File cấu hình chuẩn:** [`05-models/flash_v4.3_config.json`](../05-models/flash_v4.3_config.json)
- *(Bản FP32 `17.74 MB` dự phòng trên Drive 5 TB: `antigravity/03-flash-models/flash_v4.3_fp32.onnx`)*

---

## 1. Khác biệt bắt buộc phải đổi so với Flash v3 cũ (`flash_ocr_int8.onnx`)
| Thông số | Flash v3 cũ (`flash_ocr_int8.onnx`) | **Flash v4.3 mới (`flash_v4.3_int8.onnx`)** |
| :--- | :--- | :--- |
| **Input tensor** | `[1, 1, 32, W]` (Grayscale `[0, 1]`, pad `1.0`) | **`[1, 3, 48, W]`** (**RGB**, `(v/255 - 0.5) / 0.5` -> `[-1, 1]`, pad trắng **`+1.0`**) |
| **Bội số chiều rộng `W`** | `ceil(rawW / 4) * 4`, max `1024` | `ceil(rawW / 4) * 4`, min `32`, max `1024` |
| **Output tensor** | `logits`: `[T, 1, 230]` | `logits`: **`[T, 1, 270]`** (`T = W / 4`, gồm 230 ký tự cũ + 40 ký hiệu Toán/Lý/Hóa) |
| **Blank token** | index `0` (`<blank>`) | index `0` (`<blank>`) — **giữ nguyên logic CTC greedy decode** |

---

## 2. Hàm TypeScript chuẩn thay thế `decodeFlashLine` trong `03-ma-nguon-ocr3/localOcr.ts` (hoặc trình duyệt `onnxruntime-web`)

```ts
// crop: { width: number; height: number; data: Uint8Array | Uint8ClampedArray } (RGBA 4 bytes/pixel)
export async function decodeFlashV43Line(
  session: ort.InferenceSession,
  vocab: string[], // parse từ flash_v4.3_vocab.txt (270 dòng, vocab[0] === '<blank>')
  crop: { width: number; height: number; data: Uint8Array | Uint8ClampedArray }
): Promise<{ text: string; conf: number; charConf: number[] }> {
  // 1. Auto-trim lề trắng 2 bên (giống lúc train v4.3)
  let xStart = 0;
  let xEnd = crop.width;
  let minX = crop.width;
  let maxX = -1;
  for (let x = 0; x < crop.width; x++) {
    let hasInk = false;
    for (let y = 0; y < crop.height; y++) {
      const p = (y * crop.width + x) * 4;
      const gray = 0.299 * crop.data[p] + 0.587 * crop.data[p + 1] + 0.114 * crop.data[p + 2];
      if (gray < 225) {
        hasInk = true;
        break;
      }
    }
    if (hasInk) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
    }
  }
  if (maxX >= minX && maxX - minX + 1 >= 12) {
    xStart = Math.max(0, minX - 6);
    xEnd = Math.min(crop.width, maxX + 7);
  }
  const srcW = xEnd - xStart;
  const srcH = crop.height;

  // 2. Resize giữ tỷ lệ về H = 48, pad trắng (+1.0) về bội số của 4
  const nh = 48;
  const rawW = Math.max(16, Math.round((nh * srcW) / Math.max(1, srcH)));
  const drawW = Math.min(1024, rawW);
  const nw = Math.min(1024, Math.max(32, Math.ceil(drawW / 4) * 4));
  const plane = nh * nw;

  // NCHW float32 RGB normalized [-1, 1], nền trắng = +1.0
  const arr = new Float32Array(3 * plane).fill(1.0);
  const scaleX = srcW / Math.max(1, drawW);
  const scaleY = srcH / nh;

  for (let dy = 0; dy < nh; dy++) {
    const sy = Math.min(srcH - 1, Math.floor(dy * scaleY));
    for (let dx = 0; dx < drawW; dx++) {
      const sx = xStart + Math.min(srcW - 1, Math.floor(dx * scaleX));
      const p = (sy * crop.width + sx) * 4;
      const idx = dy * nw + dx;
      arr[idx] = (crop.data[p] / 255 - 0.5) / 0.5;             // R
      arr[plane + idx] = (crop.data[p + 1] / 255 - 0.5) / 0.5; // G
      arr[2 * plane + idx] = (crop.data[p + 2] / 255 - 0.5) / 0.5; // B
    }
  }

  // 3. Chạy ONNX Runtime
  const inputName = session.inputNames[0] || 'image';
  const out = await session.run({
    [inputName]: new ort.Tensor('float32', arr, [1, 3, nh, nw]),
  });
  const outName = session.outputNames[0] || Object.keys(out)[0];
  const logits = out[outName].data as Float32Array;
  const [T, , C] = out[outName].dims;

  // 4. CTC Greedy Decode (blank = 0)
  const chars: string[] = [];
  const charConf: number[] = [];
  let prevIdx = 0;
  for (let t = 0; t < T; t++) {
    const offset = t * C;
    let bestId = 0;
    let maxLogit = -Infinity;
    for (let c = 0; c < C; c++) {
      const v = logits[offset + c];
      if (v > maxLogit) {
        maxLogit = v;
        bestId = c;
      }
    }
    if (bestId !== 0 && bestId !== prevIdx) {
      const ch = vocab[bestId] ?? '';
      if (ch && ch !== '<blank>') {
        let sumExp = 0;
        for (let c = 0; c < C; c++) sumExp += Math.exp(logits[offset + c] - maxLogit);
        chars.push(ch);
        charConf.push(1 / sumExp);
      }
    }
    prevIdx = bestId;
  }

  const avgConf = charConf.length ? charConf.reduce((s, x) => s + x, 0) / charConf.length : 0;
  return { text: chars.join('').normalize('NFC'), conf: Number(avgConf.toFixed(4)), charConf };
}
```

## 3. Lưu ý khi tích hợp Web (`onnxruntime-web` / WASM / WebGPU)
- Đặt `flash_v4.3_int8.onnx` và `flash_v4.3_vocab.txt` trong thư mục `public/models/` (hoặc trỏ từ `05-models/`).
- Cấu hình `executionProviders: ['wasm']` (tương thích 100% với `ConvInteger`/`DynamicQuantizeLinear` của Selective INT8 trên mọi trình duyệt).
- Giữ nguyên bộ cắt dòng `det_v3.onnx` (hoặc nâng cấp sang `PP-OCRv6_tiny_det_onnx` 1.7 MB nếu muốn nhanh hơn 1.7×) và hậu xử lý `contextualCorrectLine` (`vi-distilled.json` + `am_tiet_vi.txt`).
