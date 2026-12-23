/**
 * Siêu OCR v4 — Cấu hình 4 chế độ (Flash, Bình thường, Pro, Pro + AI API)
 * và bộ định tuyến Confidence Router cho vùng ảnh khó / công thức LaTeX.
 */

export type OcrTierId = "flash" | "standard" | "pro" | "pro_api";

export interface OcrTierConfig {
  id: OcrTierId;
  label: string;
  description: string;
  targetSizeMb: string;
  detector: "det_v3";
  recognizer: "flash_crnn_int8" | "dzngo_w8" | "ensemble_dzngo_vudang";
  useBeamSearch: boolean;
  useLanguagePostProcess: boolean;
  allowExternalApi: boolean;
  /** Ngưỡng độ tin cậy tối thiểu; dưới ngưỡng này (ở pro_api) sẽ gửi crop lên API Vision */
  apiFallbackConfidence: number;
}

export const OCR_TIERS: Record<OcrTierId, OcrTierConfig> = {
  flash: {
    id: "flash",
    label: "Flash",
    description: "Siêu nhanh, siêu nhẹ (CRNN Tiny CTC INT8), phù hợp mobile/web.",
    targetSizeMb: "≤ 12 MB",
    detector: "det_v3",
    recognizer: "flash_crnn_int8",
    useBeamSearch: false,
    useLanguagePostProcess: true,
    allowExternalApi: false,
    apiFallbackConfidence: 0,
  },
  standard: {
    id: "standard",
    label: "Bình thường",
    description: "Cân bằng tốc độ và độ chính xác (dzngo INT8 KV-cache).",
    targetSizeMb: "~25–40 MB",
    detector: "det_v3",
    recognizer: "dzngo_w8",
    useBeamSearch: false,
    useLanguagePostProcess: true,
    allowExternalApi: false,
    apiFallbackConfidence: 0,
  },
  pro: {
    id: "pro",
    label: "Pro",
    description: "Độ chính xác cao nhất 100% offline (chữ in + viết tay + beam search).",
    targetSizeMb: "~80–120 MB",
    detector: "det_v3",
    recognizer: "ensemble_dzngo_vudang",
    useBeamSearch: true,
    useLanguagePostProcess: true,
    allowExternalApi: false,
    apiFallbackConfidence: 0,
  },
  pro_api: {
    id: "pro_api",
    label: "Pro + AI (API)",
    description: "Chạy Pro cục bộ trước, chỉ gửi vùng ảnh khó / công thức LaTeX sang AI Vision API.",
    targetSizeMb: "Cục bộ như Pro + API",
    detector: "det_v3",
    recognizer: "ensemble_dzngo_vudang",
    useBeamSearch: true,
    useLanguagePostProcess: true,
    allowExternalApi: true,
    apiFallbackConfidence: 0.78,
  },
};

export interface OcrLineCandidate {
  text: string;
  confidence: number;
  suspectedMath?: boolean;
  suspectedComplexTable?: boolean;
}

/**
 * Quyết định xem một dòng/vùng ảnh có cần gửi lên AI Vision API bên ngoài hay không.
 */
export function shouldEscalateToExternalApi(
  tier: OcrTierId,
  candidate: OcrLineCandidate
): boolean {
  const cfg = OCR_TIERS[tier];
  if (!cfg.allowExternalApi) return false;
  if (candidate.suspectedMath || candidate.suspectedComplexTable) return true;
  if (candidate.confidence < cfg.apiFallbackConfidence) return true;
  if (!candidate.text.trim()) return true;
  return false;
}

export type ExternalVisionProvider = "gemini" | "openai_compatible";

export interface ExternalVisionConfig {
  provider: ExternalVisionProvider;
  apiKey: string;
  model?: string;
  /** Bắt buộc nếu provider === "openai_compatible" (ví dụ: https://api.openai.com/v1) */
  baseUrl?: string;
  signal?: AbortSignal;
}

const DEFAULT_OCR_PROMPT =
  "Đọc chính xác văn bản tiếng Việt trong ảnh. Giữ nguyên dấu, xuống dòng và định dạng công thức toán bằng LaTeX ($...$). Chỉ trả về nội dung đã đọc, không giải thích thêm.";

/**
 * Gọi AI Vision API bên ngoài (Gemini hoặc OpenAI-compatible) cho một vùng ảnh base64.
 */
export async function callExternalVisionOcr(
  imageBase64: string,
  mimeType: string,
  cfg: ExternalVisionConfig,
  prompt: string = DEFAULT_OCR_PROMPT
): Promise<string> {
  if (!cfg.apiKey) {
    throw new Error("Thiếu API key cho chế độ Pro + AI (API).");
  }

  if (cfg.provider === "gemini") {
    const model = cfg.model || "gemini-2.5-flash";
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(cfg.apiKey)}`;
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: cfg.signal,
      body: JSON.stringify({
        contents: [
          {
            parts: [
              { text: prompt },
              { inline_data: { mime_type: mimeType, data: imageBase64 } },
            ],
          },
        ],
      }),
    });
    if (!res.ok) {
      throw new Error(`Gemini Vision API lỗi HTTP ${res.status}`);
    }
    const data = await res.json();
    return (data?.candidates?.[0]?.content?.parts?.[0]?.text || "").trim();
  }

  // OpenAI-compatible endpoint
  const baseUrl = (cfg.baseUrl || "https://api.openai.com/v1").replace(/\/+$/, "");
  const model = cfg.model || "gpt-4o-mini";
  const res = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${cfg.apiKey}`,
    },
    signal: cfg.signal,
    body: JSON.stringify({
      model,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: prompt },
            {
              type: "image_url",
              image_url: { url: `data:${mimeType};base64,${imageBase64}` },
            },
          ],
        },
      ],
    }),
  });
  if (!res.ok) {
    throw new Error(`OpenAI-compatible Vision API lỗi HTTP ${res.status}`);
  }
  const data = await res.json();
  return (data?.choices?.[0]?.message?.content || "").trim();
}
