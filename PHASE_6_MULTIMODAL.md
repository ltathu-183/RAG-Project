# PHASE 6: MULTIMODAL DOCUMENT INTELLIGENCE

## Objective

Extend the RAG platform to handle scanned/image-heavy financial documents using OCR and vision-language models.

**Status**: 🔮 Future (Post Phase 5)
**Priority**: Low-Medium (when >10% of corpus is scanned documents)
**Implementation Timeline**: Q3 2026+

---

## When Multimodal Becomes Necessary

Trigger conditions:
- **Scanned PDFs >10% of corpus** (currently ~0%)
- **Charts/graphs with critical information** not extractable by text-based methods
- **Complex table layouts** failing Docling extraction
- **Compliance requirement**: Image-to-text audit trail for regulated documents
- **User requests**: Specific documents failing text extraction

---

## Proposed Architecture

### 1. Document Classification Pipeline

```
Input PDF
    ↓
File Analysis
    ├─→ Is text-selectable? → Route to Phase 5 (Docling)
    ├─→ Is scanned PDF? → Route to OCR Pipeline
    └─→ Mixed content (text + images)? → Hybrid Pipeline
```

### 2. OCR Pipeline

```
Scanned PDF
    ↓
Layout Analysis (Marker / Unstructured)
    ├─→ Text regions
    ├─→ Table regions
    ├─→ Chart/image regions
    └─→ Spatial relationships
    ↓
OCR Engine (Tesseract / EasyOCR)
    ├─→ Extract text from text regions
    ├─→ Preserve layout/formatting
    └─→ Generate confidence scores
    ↓
Table Extraction (Unstructured / Azure Doc Intel)
    └─→ Structured table data
    ↓
Post-OCR Cleaning
    ├─→ Spell check
    ├─→ Format normalization
    └─→ Confidence filtering
```

### 3. Vision-Language Model Integration

```
Chart/Image/Table Image
    ↓
Vision-Language Model (GPT-4V / LLaVA)
    └─→ "Describe this chart/table:"
    ↓
Structured Extraction
    ├─→ Key metrics
    ├─→ Trends
    └─→ Insights
    ↓
Knowledge Base Storage
```

### 4. Hybrid Document Processing

```
Mixed Document (Text + Scanned Pages)
    ├─→ Page-level Classification
    ├─→ Text pages → Docling extraction
    ├─→ Scanned pages → OCR pipeline
    ├─→ Chart/Table pages → Vision-LM
    └─→ Merge results with spatial awareness
```

---

## Technology Evaluation

### OCR Engines

| Technology | Pros | Cons | Recommendation |
|---|---|---|---|
| **Tesseract** | Free, open-source, fast, no GPU needed | Lower accuracy on complex layouts | Start here for MVP |
| **EasyOCR** | Better accuracy, supports 80+ languages | Slower, requires GPU for speed | Alternative for quality |
| **PaddleOCR** | Fast, good accuracy | Less English optimization | Research-phase |

### Layout Analysis

| Technology | Pros | Cons | Recommendation |
|---|---|---|---|
| **Marker** | Fast, open-source, layout-aware | Newer, less field-tested | Primary choice |
| **Unstructured** | Comprehensive, good for tables | Complex setup, resource-intensive | Fallback option |
| **LLM Vision** (GPT-4V) | Best overall, handles complexity | Expensive, latency issues | High-value documents only |

### Vision-Language Models

| Technology | Pros | Cons | Recommendation |
|---|---|---|---|
| **GPT-4V** | SOTA performance, handles any image | Expensive ($0.03/image), API rate limits | Premium tier documents |
| **Claude 3 Vision** | Strong multimodal, context window | Similar cost, API-dependent | Alternative to GPT-4V |
| **LLaVA** | Local, free, open-source | Lower quality (~85% vs 95% accuracy) | High-volume, lower-stakes |
| **Gemini Vision** | Affordable, good balance | Quality variance, less reliable | Cost-conscious option |

---

## Implementation Plan

### Phase 6A: MVP (OCR Baseline)

**Duration**: 2-3 weeks
**Components**:
- Tesseract integration
- Basic layout detection
- OCR pipeline wrapper
- Text quality filtering

**Deliverables**:
- `app/services/ocr_service.py` - Tesseract wrapper
- `app/services/layout_detector.py` - Basic layout analysis
- Updated document ingestion to detect/route scanned PDFs
- CLI tool to batch-process scanned PDFs

**Success Criteria**:
- OCR accuracy ≥85% on test corpus
- Processing time <10s per page
- Confidence scores correctly calibrated

### Phase 6B: Vision-Language Model Integration

**Duration**: 1-2 weeks
**Components**:
- Vision-LM API wrapper (start with GPT-4V)
- Chart/table extraction
- Cost tracking

**Deliverables**:
- `app/services/vision_extractor.py` - GPT-4V wrapper
- Chart/table extraction prompts
- Cost estimation and billing alerts

**Success Criteria**:
- Accurate extraction of financial charts
- Table structure preservation ≥90%
- Cost tracking ≤$0.10/document average

### Phase 6C: Hybrid Processing Engine

**Duration**: 1-2 weeks
**Components**:
- Page-level classification (text vs. scanned)
- Routing logic
- Result merging

**Deliverables**:
- `app/services/hybrid_document_processor.py`
- Updated metadata schema with confidence scores
- Audit trail generation

**Success Criteria**:
- Correct page classification ≥95%
- Seamless handling of mixed documents
- Audit trail completeness

---

## Technology Stack

### Required Dependencies

```
# OCR
pytesseract>=0.3.10
Pillow>=10.0.0
opencv-python>=4.8.0

# Layout Detection
marker-pdf>=0.2.0  # or unstructured

# Vision-Language
openai>=1.3.0  # for GPT-4V
# or anthropic>=0.7.0  # for Claude Vision

# Document Processing
pypdf>=4.0.0
pymupdf>=1.23.0
```

### Infrastructure Requirements

- **GPU (optional)**: ~4GB VRAM for EasyOCR or LLaVA
- **Storage**: ~100GB for OCR model weights + processed document cache
- **API Keys**: OpenAI (for GPT-4V), or local LLaVA (no API needed)

---

## Cost Analysis (Optional)

### Assuming 1000 scanned documents/month

| Approach | Per-Document Cost | Monthly Cost | Notes |
|---|---|---|---|
| Tesseract (local) | $0.001-0.002 | $1-2 | Infrastructure cost only |
| LLaVA (local) | $0.005 | $5 | GPU usage, model overhead |
| GPT-4V (APIs) | $0.03-0.05 | $30-50 | Charts only, selective use |
| Hybrid (Tesseract + GPT-4V for complex) | $0.01-0.02 | $10-20 | Optimal balance |

---

## Recommended Implementation Path

### Timeline

1. **Week 1-2: Phase 6A MVP** - Get Tesseract + basic routing working
2. **Week 3-4: Phase 6B Integration** - Add GPT-4V for high-value extractions
3. **Week 5-6: Phase 6C Polish** - Hybrid processor + audit trail

### Success Metrics

- ✅ Scanned PDFs processed with ≥85% accuracy
- ✅ Average cost per document <$0.02
- ✅ Processing latency <15s per page
- ✅ Audit trail completeness 100%
- ✅ RAGAS evaluation scores maintained (no regression)

### Deployment Strategy

1. **Alpha**: Process all historical scanned PDFs offline
2. **Beta**: Real-time processing for new uploads with confidence thresholds
3. **GA**: Full production support with cost controls

---

## Alternative Approaches

### Approach 1: No Multimodal (Text-Only Strategy)
- **Pros**: Simpler, no new dependencies, lower cost
- **Cons**: Scanned documents unsearchable, compliance gaps
- **When**: If <5% of corpus remains scanned

### Approach 2: Full Vision-LM (GPT-4V Everywhere)
- **Pros**: Highest quality, consistent
- **Cons**: Very expensive (~$30-50/month), slow
- **When**: Only for premium/regulatory-critical documents

### Approach 3: Hybrid Local (Tesseract + LLaVA)
- **Pros**: No external APIs, full control, lower cost
- **Cons**: Lower quality, GPU required, model management
- **When**: Privacy-critical deployments (regulated enterprises)

---

## Known Limitations

1. **OCR Accuracy**: Best-effort 85-95%, never 100%
2. **Complex Layouts**: Multi-column layouts, sidebars, footers challenging
3. **Handwriting**: Not supported (Tesseract struggles)
4. **Non-Latin Scripts**: Limited support (better with EasyOCR)
5. **Cost**: Vision-LM models expensive for high-volume processing

---

## Questions for Phase 6 Implementation

Before starting Phase 6, answer:

1. **What % of corpus are scanned documents?** (Current: 0%)
2. **Are scanned docs critical for business?** (Yes/No)
3. **Budget for multimodal processing?** ($0 / $100-500/month)
4. **Privacy/compliance requirements?** (Local only / API OK)
5. **Accuracy requirements?** (85% acceptable / Need 95%+)
6. **Timeline?** (Low priority / Needed within 3 months)

---

## Future Enhancements

- [ ] Fine-tune Tesseract on financial document fonts
- [ ] Custom layout models for SEC filings
- [ ] Automated quality assessment for OCR
- [ ] Document re-scans for low-confidence results
- [ ] Handwriting support (Phase 7?)
- [ ] Language detection and auto-translation
- [ ] Batch processing optimization
- [ ] Cost optimization (selecting OCR engine per document type)

---

## References

- **Tesseract Docs**: https://github.com/UB-Mannheim/tesseract/wiki
- **GPT-4V Vision Guide**: https://platform.openai.com/docs/guides/vision
- **LLaVA GitHub**: https://github.com/haotian-liu/LLaVA
- **Marker**: https://github.com/VikParuchuri/marker
- **Unstructured**: https://docs.unstructured.io/

---

## Document History

| Version | Date | Author | Notes |
|---|---|---|---|
| 0.1 | 2026-06-04 | Copilot | Initial Phase 6 architecture design |
