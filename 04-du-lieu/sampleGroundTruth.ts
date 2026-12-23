export type SampleCategory =
  | 'handwriting'
  | 'handwriting-rotated'
  | 'math-formula'
  | 'figure-proof'
  | 'chalkboard'
  | 'printed'
  | 'book-pdf'
  | 'synthetic';

export interface GroundTruthSample {
  id: string;
  file: string;
  url: string;
  title: string;
  category: SampleCategory;
  text: string;
  plainText?: string;
  notes: string;
  expectedRegions: string[];
  expectedRotation?: number;
  pdfPage?: number;
  recommendedPre?: Record<string, unknown>;
  expectedTable?: { rows: number; cols: number; cells?: Array<{ r: number; c: number; text: string }> };
  expectedLatex?: string;
}

export interface ExternalReferenceSpec {
  id: string;
  filePattern: string;
  file: string;
  title: string;
  category: SampleCategory;
  text: string;
  plainText?: string;
  notes: string;
  expectedRegions: string[];
  expectedRotation?: number;
  pdfPage?: number;
  recommendedPre?: Record<string, unknown>;
  expectedLatex?: string;
}

// Lightweight built-in samples kept inside public/assets/aistudio (total < 1MB) so Preview loads fast everywhere
export const VERIFIED_GROUND_TRUTH: GroundTruthSample[] = [
  {
    id: 'hw_0',
    file: 'hw_0.jpg',
    url: '/assets/aistudio/hw_0_74823335.jpg',
    title: 'Viết tay 01 — Văn xuôi sạch (hw_0)',
    category: 'handwriting',
    text: 'Thế nhưng, những người đã bỏ công đi tìm không buồn, cũng không vứt trở lại',
    notes: '1 dòng viết tay sạch, nét mực đều, đáp án chuẩn từ TAI_LIEU_PHU.txt.',
    expectedRegions: ['handwriting'],
    recommendedPre: { deskew: true, autoRotate: true, removeLines: false },
  },
  {
    id: 'hw_0_pre',
    file: 'hw_0_tien_xu_ly.png',
    url: '/assets/aistudio/hw_0_tien_xu_ly_61f515cd.png',
    title: 'Viết tay 01 — Đã tiền xử lý (hw_0_tien_xu_ly)',
    category: 'handwriting',
    text: 'Thế nhưng, những người đã bỏ công đi tìm không buồn, cũng không vứt trở lại',
    notes: 'Ảnh hw_0 sau tiền xử lý làm sạch nền.',
    expectedRegions: ['handwriting'],
    recommendedPre: { deskew: false, autoRotate: false, trim: false, removeLines: false },
  },
  {
    id: 'hw_0_vung',
    file: 'hw_0_vung_dong.png',
    url: '/assets/aistudio/hw_0_vung_dong_5fc763e0.png',
    title: 'Viết tay 01 — Khoanh vùng dòng (hw_0_vung_dong)',
    category: 'handwriting',
    text: 'Thế nhưng, những người đã bỏ công đi tìm không buồn, cũng không vứt trở lại',
    notes: 'Ảnh hw_0 có khung phát hiện vùng dòng chữ.',
    expectedRegions: ['handwriting'],
    recommendedPre: { deskew: false, autoRotate: false, trim: false, removeLines: false },
  },
  {
    id: 'hw_1',
    file: 'hw_1.jpg',
    url: '/assets/aistudio/hw_1_bcccf2bc.jpg',
    title: 'Viết tay 02 — Văn xuôi nối tiếp (hw_1)',
    category: 'handwriting',
    text: 'đống phế liệu. Họ vẫn lau sạch từng vết bẩn, vẫn lưu giữ cẩn thận.',
    notes: '1 dòng viết tay nối tiếp hw_0, nhiều dấu thanh (sắc, nặng, ngã, hỏi).',
    expectedRegions: ['handwriting'],
    recommendedPre: { deskew: true, autoRotate: true, removeLines: false },
  },
  {
    id: 'vietocr_sample',
    file: 'vietocr_sample.png',
    url: '/assets/aistudio/vietocr_sample_9c2cf7a0.png',
    title: 'Mẫu lưới chữ in VietOCR (Việt + Anh)',
    category: 'printed',
    text: 'Như trên; Viêm da khác LÊ VĂN THỨC Repurchases Nguyễn Thị Hồng Huế khởi nghĩa lam sơn gồm ba giai đoạn lớn: hoạt động ở vùng núi thanh hoá (1418-1423) MONIKER 038071004740 ngoài ra rất phổ biến các loại rượu ngâm hỗn hợp nhiều loại động 1.21 Silliest NGUYỄN THỊ NGOÃN REAL MADRID BẤT NGỜ ĐƯỢC TRỌNG TÀI CHO HƯỞNG MỘT QUẢ PENALTY GÂY TRANH CÃI she more than doubled the party\'s vote in the constituency Thanh Xuân - Hà Nội - Việt Nam these have come at a cost of selling land 001085019081 030010001197 2006 And Was Featured On Tech News Blog Techcrunch [1] Trong Đó Có Tổng Binh',
    notes: 'Ảnh tổng hợp 20 đoạn chữ in Việt/Anh chuẩn từ bộ kiểm thử VietOCR.',
    expectedRegions: ['text'],
    recommendedPre: { trim: false, autoRotate: false },
  },
  {
    id: 'vietocr_page',
    file: 'vietocr_page.jpg',
    url: '/assets/aistudio/vietocr_page_7c806f6c.jpg',
    title: 'Sơ đồ kiến trúc CNN + Transformer VietOCR',
    category: 'printed',
    text: 'NGUYỄN ĐỨC TUÂN <eos> Softmax Linear Decoder Encoder Add & Norm Feedforward skip connection Multi-Head Attention Encoder Add & Norm Feedforward skip connection Multi-Head Attention Masked Multi-Head Attention Positional Encoding Embedding Freature map CNN <sos> NGUYỄN ĐỨC NGUYỄN ĐỨC TUÂN',
    notes: 'Sơ đồ khối Encoder-Decoder kèm chú thích tiếng Anh và tên tiếng Việt.',
    expectedRegions: ['text'],
    recommendedPre: { trim: false, autoRotate: false },
  },
];

// Metadata-only reference specs for optional user-uploaded heavy PDFs / camera captures (not bundled in dist/ so Preview loads cleanly)
export const EXTERNAL_GROUND_TRUTH_SPECS: ExternalReferenceSpec[] = [
  {
    id: 'toan11_p10',
    filePattern: 'toan-11',
    pdfPage: 10,
    file: '1-toan-11-tap-1-ket-noi-tri-thuc.pdf (tr.10)',
    title: 'SGK Toán 11 KNTT — Trang 10 (Đổi độ/radian & Bảng 2×10)',
    category: 'book-pdf',
    text: 'Ví dụ 3: 45° = π/4; 150° = 5π/6. Bảng tương ứng Độ - Radian 0° đến 180°. Độ dài cung tròn l = Rα.',
    expectedRegions: ['text', 'table'],
    expectedLatex: 'l = R\\alpha',
    recommendedPre: { trim: false, autoRotate: false, deskew: false, removeLines: false },
    notes: 'Tham chiếu tự động khi người dùng tải lên PDF SGK Toán 11 KNTT.',
  },
  {
    id: 'vatli11_p10',
    filePattern: 'vl-11',
    pdfPage: 10,
    file: '3-sgk-vl-11-kntt.pdf (tr.10)',
    title: 'SGK Vật lí 11 KNTT — Trang 10 (Dao động điều hòa & Đồ thị)',
    category: 'book-pdf',
    text: 'CHƯƠNG I - DAO ĐỘNG ĐIỀU HÒA. Đồ thị li độ - thời gian Hình 1.3. Điểm Q dao động điều hòa x = OM cos(ωt + φ).',
    expectedRegions: ['text', 'figure'],
    expectedLatex: 'x = OM\\cos(\\omega t + \\varphi)',
    recommendedPre: { trim: false, autoRotate: false, deskew: false, removeLines: false },
    notes: 'Tham chiếu tự động khi người dùng tải lên PDF SGK Vật lí 11 KNTT.',
  },
  {
    id: 'hoahoc11_p10',
    filePattern: 'hoa-hoc-11',
    pdfPage: 10,
    file: '6-sach-giao-khoa-hoa-hoc-11.pdf (tr.10)',
    title: 'SGK Hóa học 11 KNTT — Trang 10 (Hằng số cân bằng & Bảng 1.2)',
    category: 'book-pdf',
    text: 'Cân bằng hóa học 2HI(g) ⇌ H2(g) + I2(g). Bảng 1.2 Nồng độ các chất 5×7. K_C = [HI]^2 / ([H2][I2]).',
    expectedRegions: ['text', 'table'],
    expectedLatex: 'K_C = \\frac{[HI]^2}{[H_2][I_2]}',
    recommendedPre: { trim: false, autoRotate: false, deskew: false, removeLines: false },
    notes: 'Tham chiếu tự động khi người dùng tải lên PDF SGK Hóa học 11 KNTT.',
  },
  {
    id: 'img_090505',
    filePattern: '090505',
    file: 'IMG_20261006_090505.jpg',
    title: 'Giấy nháp Ngữ văn 01 — 2 cột + bảng GIẤY NHÁP',
    category: 'handwriting-rotated',
    text: 'KÌ THI CHỌC II Môn thi Văn Họ và tên: Kha Thủy Tiên SBD: 100458 GIẤY NHÁP CHỮ KÝ CBCT1 Chí Phèo hiện lên chân thực, đa chiều.',
    expectedRegions: ['table', 'handwriting'],
    expectedRotation: 90,
    recommendedPre: { trim: true, autoRotate: true, deskew: true, removeLines: false },
    notes: 'Khớp tự động khi nạp ảnh IMG_20261006_090505.',
  },
  {
    id: 'img_230456',
    filePattern: '230456',
    file: 'IMG_20261006_230456.jpg',
    title: 'Toán 11 — Công thức lượng giác phân số',
    category: 'math-formula',
    text: '6/ B = (sin 3x + 2 sin 4x + sin 5x) / (sin 2x + 2 sin 3x + sin 4x) = sin 4x / sin 3x',
    expectedRegions: ['formula', 'handwriting'],
    expectedRotation: 90,
    expectedLatex: '\\frac{\\sin 3x + 2\\sin 4x + \\sin 5x}{\\sin 2x + 2\\sin 3x + \\sin 4x}',
    recommendedPre: { trim: true, autoRotate: true, removeLines: true, inkEnhance: true },
    notes: 'Khớp tự động khi nạp ảnh IMG_20261006_230456.',
  },
  {
    id: 'img_223334',
    filePattern: '223334',
    file: 'IMG_20261101_223334.jpg',
    title: 'Hình học 11 — Thiết diện ngũ giác QPRNM (Hình chóp S.ABCD)',
    category: 'figure-proof',
    text: 'Gọi E = MN ∩ BC, F = MN ∩ CD, Q = EP ∩ SB, R = FP ∩ SD => Thiết diện QPRNM là hình ngũ giác.',
    expectedRegions: ['figure', 'handwriting'],
    expectedRotation: 90,
    recommendedPre: { trim: true, autoRotate: true, inkEnhance: true },
    notes: 'Khớp tự động khi nạp ảnh IMG_20261101_223334.',
  },
  {
    id: 'img_161548',
    filePattern: '161548',
    file: 'IMG_20261027_161548.jpg',
    title: 'Bảng phấn xanh — Chữ phấn trắng (đảo nền tối)',
    category: 'chalkboard',
    text: '5/ Trường Qua văn bản trên em thấy được cơn giận có thể là nhất thời nhưng hậu quả của nó sẽ còn mãi.',
    expectedRegions: ['handwriting'],
    expectedRotation: 90,
    recommendedPre: { invertDarkBg: true, autoRotate: true, illumination: true },
    notes: 'Khớp tự động khi nạp ảnh bảng phấn xanh IMG_20261027_161548.',
  },
];

export function matchExternalReferenceSpec(fileName: string): ExternalReferenceSpec | null {
  const lower = fileName.toLowerCase();
  return EXTERNAL_GROUND_TRUTH_SPECS.find((s) => lower.includes(s.filePattern.toLowerCase())) || null;
}

export function createSyntheticCompositeCanvas(): {
  canvas: HTMLCanvasElement;
  sample: Omit<GroundTruthSample, 'url'> & { canvas: HTMLCanvasElement };
} {
  const cv = document.createElement('canvas');
  cv.width = 760;
  cv.height = 980;
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, cv.width, cv.height);

  // 1. Printed text paragraph
  ctx.fillStyle = '#0f172a';
  ctx.font = '22px Arial, sans-serif';
  ctx.fillText('Bai 1: Khao sat phan ung hoa hoc trong dung dich', 60, 105);
  ctx.fillText('Tinh nong do mol cua dung dich thu duoc sau phan ung.', 60, 140);

  // 2. Centered formula band
  ctx.font = 'bold 20px Arial, sans-serif';
  ctx.fillText('H2SO4 + 2NaOH', 290, 235);
  ctx.fillRect(280, 248, 200, 3);
  ctx.fillText('Na2SO4 + 2H2O', 290, 275);

  // 3. 3x3 ruled table
  const tx = 80, ty = 340, cw = 180, ch = 48;
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 3;
  for (let r = 0; r <= 3; r++) {
    ctx.beginPath();
    ctx.moveTo(tx, ty + r * ch);
    ctx.lineTo(tx + 3 * cw, ty + r * ch);
    ctx.stroke();
  }
  for (let c = 0; c <= 3; c++) {
    ctx.beginPath();
    ctx.moveTo(tx + c * cw, ty);
    ctx.lineTo(tx + c * cw, ty + 3 * ch);
    ctx.stroke();
  }
  ctx.font = '18px Arial, sans-serif';
  const tblData = [
    ['Chat', 'So mol', 'Khoi luong'],
    ['Fe', '0.1', '5.6 g'],
    ['Cu', '0.2', '12.8 g'],
  ];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      ctx.fillText(tblData[r][c], tx + c * cw + 14, ty + r * ch + 31);
    }
  }

  // 4. Geometry figure (triangle with altitude)
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(380, 580);
  ctx.lineTo(200, 840);
  ctx.lineTo(560, 840);
  ctx.closePath();
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(380, 580);
  ctx.lineTo(380, 840);
  ctx.stroke();

  const expectedText =
    'Bai 1: Khao sat phan ung hoa hoc trong dung dich\n' +
    'Tinh nong do mol cua dung dich thu duoc sau phan ung.\n' +
    'H2SO4 + 2NaOH\n' +
    'Na2SO4 + 2H2O\n' +
    '| Chat | So mol | Khoi luong |\n| --- | --- | --- |\n| Fe | 0.1 | 5.6 g |\n| Cu | 0.2 | 12.8 g |';

  const expectedPlainText =
    'Bai 1: Khao sat phan ung hoa hoc trong dung dich\n' +
    'Tinh nong do mol cua dung dich thu duoc sau phan ung.\n' +
    'H2SO4 + 2NaOH\n' +
    'Na2SO4 + 2H2O\n' +
    'Chat So mol Khoi luong\n' +
    'Fe 0.1 5.6 g\n' +
    'Cu 0.2 12.8 g';

  return {
    canvas: cv,
    sample: {
      id: 'synthetic_composite',
      file: 'synthetic_composite.png',
      title: 'Trang tổng hợp chuẩn (Chữ + Công thức + Bảng 3×3 + Hình)',
      category: 'synthetic',
      text: expectedText,
      plainText: expectedPlainText,
      notes: 'Trang vẽ Canvas chuẩn để kiểm chứng layout, bảng 3×3, công thức và hình vẽ.',
      expectedRegions: ['text', 'formula', 'table', 'figure'],
      expectedTable: {
        rows: 3,
        cols: 3,
        cells: tblData.flatMap((row, r) => row.map((text, c) => ({ r, c, text }))),
      },
      expectedLatex: '\\frac{H_2SO_4 + 2NaOH}{Na_2SO_4 + 2H_2O}',
      canvas: cv,
    },
  };
}
