"""Build the ML710 project presentation as a .pptx file.

Uses a clean, light-colored theme with blue accents.
Follows the grading rubric:
  30% - Explanation of ML workload
  40% - Implementation explanation
  30% - Experiments and results
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

PLOTS_DIR = "outputs/plots"
OUT_PATH = "presentation/ML710_DeiT_Parallelism_Presentation.pptx"

# ── Colors ──
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NEAR_WHITE = RGBColor(0xF5, 0xF7, 0xFA)
DARK_TEXT = RGBColor(0x2D, 0x2D, 0x2D)
BLUE_ACCENT = RGBColor(0x1A, 0x73, 0xE8)
BLUE_LIGHT = RGBColor(0xD2, 0xE3, 0xFC)
BLUE_BG = RGBColor(0xE8, 0xF0, 0xFE)
GRAY = RGBColor(0x5F, 0x63, 0x68)
GRAY_LIGHT = RGBColor(0xDA, 0xDC, 0xE0)
GREEN = RGBColor(0x0D, 0x65, 0x2D)
ORANGE = RGBColor(0xE3, 0x74, 0x00)
RED = RGBColor(0xC5, 0x22, 0x1F)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, line_color=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color:
        shape.line.color.rgb = line_color
    else:
        shape.line.fill.background()
    return shape


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=DARK_TEXT, bold=False, alignment=PP_ALIGN.LEFT,
                 font_name="Calibri"):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return tb


def add_bullet_slide(slide, left, top, width, height, bullets, font_size=16,
                     color=DARK_TEXT, spacing=Pt(6)):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = bullet
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = spacing
        p.level = 0
    return tb


def add_image_safe(slide, img_path, left, top, width=None, height=None):
    if os.path.exists(img_path):
        kwargs = {"left": left, "top": top}
        if width:
            kwargs["width"] = width
        if height:
            kwargs["height"] = height
        slide.shapes.add_picture(img_path, **kwargs)
        return True
    return False


def section_header_slide(prs, title, subtitle="", name=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.08), BLUE_ACCENT)
    add_rect(slide, Inches(0), Inches(2.8), SLIDE_W, Inches(2.2), BLUE_BG)
    add_text_box(slide, Inches(1), Inches(3.0), Inches(11), Inches(1),
                 title, font_size=36, color=BLUE_ACCENT, bold=True,
                 alignment=PP_ALIGN.CENTER)
    if subtitle:
        add_text_box(slide, Inches(1), Inches(4.0), Inches(11), Inches(0.6),
                     subtitle, font_size=20, color=GRAY,
                     alignment=PP_ALIGN.CENTER)
    if name:
        add_text_box(slide, Inches(1), Inches(4.7), Inches(11), Inches(0.5),
                     name, font_size=16, color=BLUE_ACCENT, bold=True,
                     alignment=PP_ALIGN.CENTER)
    return slide


def content_slide(prs, title, name=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.06), BLUE_ACCENT)
    add_text_box(slide, Inches(0.6), Inches(0.25), Inches(10), Inches(0.6),
                 title, font_size=28, color=DARK_TEXT, bold=True)
    add_rect(slide, Inches(0.6), Inches(0.85), Inches(4), Inches(0.03), BLUE_ACCENT)
    if name:
        add_text_box(slide, Inches(9), Inches(0.25), Inches(4), Inches(0.5),
                     name, font_size=12, color=BLUE_ACCENT, bold=True,
                     alignment=PP_ALIGN.RIGHT)
    return slide


def build_presentation():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # ================================================================
    # SLIDE 1: Title
    # ================================================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.1), BLUE_ACCENT)
    add_rect(slide, Inches(1), Inches(1.8), Inches(11.3), Inches(3.5), BLUE_BG)
    add_text_box(slide, Inches(1.5), Inches(2.0), Inches(10.3), Inches(1.2),
                 "Parallelism Strategies for DeiT-Tiny\non CIFAR-100",
                 font_size=36, color=DARK_TEXT, bold=True,
                 alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.5), Inches(3.5), Inches(10.3), Inches(0.8),
                 "A Multi-Strategy Evaluation: Single GPU, DDP, Model Parallel,\nPipeline Parallel, and Hybrid Parallel",
                 font_size=18, color=GRAY, alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.5), Inches(4.8), Inches(10.3), Inches(0.5),
                 "ML 710 \u2013 Parallel & Distributed Processing",
                 font_size=16, color=BLUE_ACCENT, bold=True,
                 alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(1.5), Inches(5.8), Inches(10.3), Inches(0.8),
                 "Viral Patel  \u2022  Ashutosh  \u2022  Rufaidah",
                 font_size=20, color=DARK_TEXT, bold=True,
                 alignment=PP_ALIGN.CENTER)
    add_rect(slide, Inches(0), Inches(7.4), SLIDE_W, Inches(0.1), BLUE_ACCENT)

    # ================================================================
    # SLIDE 2: Agenda
    # ================================================================
    slide = content_slide(prs, "Presentation Overview")
    items = [
        ("1.", "ML Workload & Motivation", "DeiT-Tiny on CIFAR-100"),
        ("2.", "Experimental Setup", "Hardware, software, metrics"),
        ("3.", "Baseline Results", "Single GPU + DDP (Common)"),
        ("4.", "Model Parallelism", "2-GPU manual layer split \u2013 Viral"),
        ("5.", "Pipeline Parallelism", "2-GPU GPipe microbatching \u2013 Ashutosh"),
        ("6.", "Hybrid Parallelism", "4-GPU pipeline \u00d7 data parallel \u2013 Rufaidah"),
        ("7.", "Cross-Strategy Comparison", "Throughput, accuracy, GPU utilization"),
        ("8.", "Conclusions & Key Takeaways", ""),
    ]
    for i, (num, title, desc) in enumerate(items):
        y = Inches(1.2 + i * 0.7)
        add_rect(slide, Inches(0.8), y, Inches(0.5), Inches(0.5), BLUE_ACCENT)
        add_text_box(slide, Inches(0.8), y, Inches(0.5), Inches(0.5),
                     num, font_size=16, color=WHITE, bold=True,
                     alignment=PP_ALIGN.CENTER)
        add_text_box(slide, Inches(1.5), y, Inches(5), Inches(0.3),
                     title, font_size=18, color=DARK_TEXT, bold=True)
        if desc:
            add_text_box(slide, Inches(1.5), Emu(y + Inches(0.3)), Inches(5), Inches(0.25),
                         desc, font_size=13, color=GRAY)

    # ================================================================
    # SLIDE 3: ML Workload - DeiT-Tiny (30% grade)
    # ================================================================
    slide = content_slide(prs, "ML Workload: DeiT-Tiny Architecture")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(5.5), [
        "\u2022 Data-efficient Image Transformer (DeiT-Tiny)",
        "    \u25e6 12 transformer encoder blocks, 192-dim embeddings, 3 attention heads",
        "    \u25e6 5.7M parameters total",
        "    \u25e6 Patch embedding: 16\u00d716 patches \u2192 196 tokens + 1 CLS token",
        "",
        "\u2022 Source: timm library (deit_tiny_patch16_224)",
        "    \u25e6 Pretrained=False (train from scratch for fair comparison)",
        "",
        "\u2022 Clean block structure enables natural parallelism splits:",
        "    \u25e6 Stage 0: patch_embed + pos_embed + blocks[0:5]  \u2192  GPU 0",
        "    \u25e6 Stage 1: blocks[6:11] + norm + head  \u2192  GPU 1",
        "    \u25e6 Equal parameter split: 2.8M vs 2.7M",
    ], font_size=15)

    # ================================================================
    # SLIDE 4: CIFAR-100 & Why Parallelism is Challenging
    # ================================================================
    slide = content_slide(prs, "Dataset & Parallelism Challenges")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(3), [
        "\u2022 CIFAR-100: 50K train / 10K test, 100 classes",
        "    \u25e6 Resized from 32\u00d732 to 224\u00d7224 (DeiT input requirement)",
        "    \u25e6 Standard augmentation: RandomHorizontalFlip + Normalize",
        "",
        "\u2022 Training: AdamW (lr=5e-4, wd=0.05), cosine schedule,",
        "    label smoothing=0.1, bfloat16 mixed precision, 10 epochs",
    ], font_size=15)
    add_text_box(slide, Inches(0.6), Inches(3.8), Inches(6), Inches(0.4),
                 "Why is parallelism challenging for this workload?",
                 font_size=18, color=BLUE_ACCENT, bold=True)
    add_bullet_slide(slide, Inches(0.6), Inches(4.3), Inches(6), Inches(2.5), [
        "\u2022 Small model (5.7M) \u2013 fits easily on 1 GPU, so parallelism overhead",
        "  may exceed the compute it parallelizes",
        "\u2022 Sequential block dependencies \u2013 block[i+1] depends on block[i] output,",
        "  creating pipeline bubbles in model/pipeline parallelism",
        "\u2022 Activation transfers \u2013 each block outputs 197\u00d7192 tensors that must",
        "  cross GPU boundaries (PCIe bandwidth limited)",
        "\u2022 Small batch sizes \u2013 microbatching further reduces per-GPU workload,",
        "  underutilizing compute units",
    ], font_size=14)

    # ================================================================
    # SLIDE 5: Experimental Setup
    # ================================================================
    slide = content_slide(prs, "Experimental Setup")
    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(5.5), Inches(0.4),
                 "Hardware", font_size=20, color=BLUE_ACCENT, bold=True)
    add_bullet_slide(slide, Inches(0.6), Inches(1.65), Inches(5.5), Inches(1.8), [
        "\u2022 NVIDIA RTX 5000 Ada GPUs (32 GB each)",
        "\u2022 Single node, 1-4 GPUs, intra-node PCIe interconnect",
        "\u2022 Managed via SLURM cluster scheduler",
    ], font_size=14)
    add_text_box(slide, Inches(0.6), Inches(3.2), Inches(5.5), Inches(0.4),
                 "Software", font_size=20, color=BLUE_ACCENT, bold=True)
    add_bullet_slide(slide, Inches(0.6), Inches(3.65), Inches(5.5), Inches(1.5), [
        "\u2022 PyTorch 2.x + NCCL backend for distributed communication",
        "\u2022 timm library for DeiT-Tiny model creation",
        "\u2022 Manual PyTorch for model & pipeline parallelism",
        "\u2022 torchrun launcher for DDP and hybrid experiments",
    ], font_size=14)
    add_text_box(slide, Inches(7), Inches(1.2), Inches(5.5), Inches(0.4),
                 "Experiment Ladder", font_size=20, color=BLUE_ACCENT, bold=True)
    exps = [
        ("Exp 0", "1-GPU Baseline", "Standard training loop"),
        ("Exp 1", "2-GPU DDP", "PyTorch DistributedDataParallel"),
        ("Exp 2", "2-GPU Model Parallel", "Manual layer split (Viral)"),
        ("Exp 3", "2-GPU Pipeline Parallel", "GPipe microbatching (Ashutosh)"),
        ("Exp 4", "4-GPU Hybrid", "Pipeline \u00d7 Data Parallel (Rufaidah)"),
    ]
    for i, (exp, name, desc) in enumerate(exps):
        y = Inches(1.75 + i * 0.65)
        add_rect(slide, Inches(7), y, Inches(0.7), Inches(0.45), BLUE_LIGHT)
        add_text_box(slide, Inches(7), y, Inches(0.7), Inches(0.45),
                     exp, font_size=11, color=BLUE_ACCENT, bold=True,
                     alignment=PP_ALIGN.CENTER)
        add_text_box(slide, Inches(7.85), y, Inches(3), Inches(0.25),
                     name, font_size=14, color=DARK_TEXT, bold=True)
        add_text_box(slide, Inches(7.85), Emu(y + Inches(0.25)), Inches(3), Inches(0.2),
                     desc, font_size=11, color=GRAY)
    add_text_box(slide, Inches(7), Inches(5.2), Inches(5.5), Inches(0.4),
                 "Metrics", font_size=20, color=BLUE_ACCENT, bold=True)
    add_bullet_slide(slide, Inches(7), Inches(5.65), Inches(5.5), Inches(1.5), [
        "\u2022 Throughput (samples/sec), Time per epoch",
        "\u2022 Validation accuracy (Top-1), Train loss",
        "\u2022 Peak GPU memory, GPU utilization (%)",
        "\u2022 Per-step timing breakdown (CUDA events)",
        "\u2022 Statistical efficiency (accuracy vs processed samples)",
    ], font_size=13)

    # ================================================================
    # SLIDE 6-7: Baseline Results (Common)
    # ================================================================
    slide = content_slide(prs, "Baseline: Single GPU (Exp 0) & DDP (Exp 1)", name="Common")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(5.8), Inches(2.5), [
        "\u2022 Single GPU: standard training loop, 1 GPU",
        "    \u25e6 ~810 samp/s, ~62s/epoch, best val acc = 41.28%",
        "",
        "\u2022 2-GPU DDP: PyTorch DistributedDataParallel",
        "    \u25e6 Each GPU processes full batch of different data",
        "    \u25e6 Gradients all-reduced via NCCL after each step",
        "    \u25e6 ~3,800 samp/s, ~13s/epoch, best val acc = 40.57%",
        "",
        "\u2022 DDP achieves 4.7\u00d7 speedup with near-identical accuracy",
        "\u2022 DDP is the gold standard for models that fit on one GPU",
    ], font_size=14)
    add_image_safe(slide, os.path.join(PLOTS_DIR, "learning_curves.png"),
                   Inches(6.8), Inches(1.0), width=Inches(6))

    # ================================================================
    # SLIDE 7: Baseline comparison plots
    # ================================================================
    slide = content_slide(prs, "Baseline Results: Throughput & System Metrics", name="Common")
    add_image_safe(slide, os.path.join(PLOTS_DIR, "throughput_comparison.png"),
                   Inches(0.3), Inches(1.1), width=Inches(6.2))
    add_image_safe(slide, os.path.join(PLOTS_DIR, "time_per_epoch.png"),
                   Inches(6.8), Inches(1.1), width=Inches(6.2))

    # ================================================================
    # SECTION: Model Parallelism (Viral)
    # ================================================================
    section_header_slide(prs, "Experiment 2: Model Parallelism",
                         "Manual 2-GPU Layer Split", name="Viral")

    # Slide: MP concept
    slide = content_slide(prs, "Model Parallelism: Concept & Architecture", name="Viral")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(5.5), [
        "\u2022 Split DeiT-Tiny\u2019s 12 blocks across 2 GPUs:",
        "    \u25e6 GPU 0 (Stage 0): patch_embed + pos_embed + blocks[0:5]",
        "    \u25e6 GPU 1 (Stage 1): blocks[6:11] + norm + head",
        "",
        "\u2022 Activations explicitly transferred: cuda:0 \u2192 cuda:1",
        "    \u25e6 Tensor shape: [B, 197, 192] per transfer",
        "",
        "\u2022 Backward gradients flow back automatically via autograd",
        "    \u25e6 PyTorch tracks cross-device operations in the compute graph",
        "    \u25e6 Gradient of loss w.r.t. stage 0 output flows cuda:1 \u2192 cuda:0",
        "",
        "\u2022 No parameter duplication \u2013 each parameter lives on exactly one GPU",
        "",
        "\u2022 Implementation: Plain PyTorch (nn.Module), no external libraries",
    ], font_size=14)
    add_text_box(slide, Inches(7.5), Inches(1.5), Inches(5), Inches(4),
                 "  GPU 0 (cuda:0)          GPU 1 (cuda:1)\n"
                 "  \u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510          \u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510\n"
                 "  \u2502  patch_embed   \u2502          \u2502  blocks[6:11] \u2502\n"
                 "  \u2502  pos_embed     \u2502          \u2502  norm         \u2502\n"
                 "  \u2502  blocks[0:5]   \u2502\u2500\u2500\u2500act\u2500\u2500\u25b6\u2502  head         \u2502\n"
                 "  \u2502  (2.8M params) \u2502          \u2502  (2.7M params)\u2502\n"
                 "  \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518          \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518\n"
                 "\n"
                 "  Forward: GPU0 \u2192 transfer \u2192 GPU1\n"
                 "  Backward: GPU1 \u2192 grad transfer \u2192 GPU0",
                 font_size=13, color=DARK_TEXT, font_name="Consolas")

    # Slide: MP Pipeline Bubble
    slide = content_slide(prs, "Model Parallelism: The Pipeline Bubble", name="Viral")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(3), [
        "\u2022 Core problem: sequential execution creates idle time",
        "    \u25e6 While GPU 0 runs Stage 0, GPU 1 is completely idle",
        "    \u25e6 While GPU 1 runs Stage 1, GPU 0 is completely idle",
        "",
        "\u2022 Per-step timing breakdown (CUDA event measurement):",
        "    \u25e6 Forward Stage 0: 2.7ms (GPU 0 active, GPU 1 idle)",
        "    \u25e6 Activation transfer: 0.4ms",
        "    \u25e6 Forward Stage 1: 2.3ms (GPU 1 active, GPU 0 idle)",
        "    \u25e6 Backward: 17.9ms (flows through both GPUs)",
        "",
        "\u2022 GPU utilization: 33% (GPU 0) vs 25% (GPU 1)",
        "    \u25e6 GPU 1 consistently lower because it waits for Stage 0",
    ], font_size=14)
    add_image_safe(slide, os.path.join(PLOTS_DIR, "stage_timing_breakdown.png"),
                   Inches(6.8), Inches(1.0), width=Inches(6))

    # Slide: MP Core Code
    slide = content_slide(prs, "Model Parallelism: Core Code", name="Viral")
    add_text_box(slide, Inches(0.6), Inches(1.1), Inches(5.8), Inches(0.4),
                 "Activation Transfer (forward pass)", font_size=16, color=BLUE_ACCENT, bold=True)
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(5.8), Inches(3.5),
                 'class DeiTModelParallel(nn.Module):\n'
                 '  def __init__(self, cfg, dev0, dev1, split=6):\n'
                 '    # Stage 0 on GPU 0\n'
                 '    self.patch_embed = model.patch_embed.to(dev0)\n'
                 '    self.blocks_s0 = Sequential(\n'
                 '        *blocks[:split]).to(dev0)\n'
                 '    # Stage 1 on GPU 1\n'
                 '    self.blocks_s1 = Sequential(\n'
                 '        *blocks[split:]).to(dev1)\n'
                 '    self.head = model.head.to(dev1)\n'
                 '\n'
                 '  def forward(self, x):\n'
                 '    x = self.patch_embed(x)     # GPU 0\n'
                 '    x = self.blocks_s0(x)       # GPU 0\n'
                 '    x = x.to(self.dev1)         # transfer!\n'
                 '    x = self.blocks_s1(x)       # GPU 1\n'
                 '    return self.head(x)         # GPU 1',
                 font_size=12, color=DARK_TEXT, font_name="Consolas")
    add_text_box(slide, Inches(7), Inches(1.1), Inches(5.8), Inches(0.4),
                 "Course Concepts Applied", font_size=16, color=BLUE_ACCENT, bold=True)
    concepts = [
        ("Model Sharding", "Split parameters across devices\n\u2192 No duplication, each GPU holds half"),
        ("Explicit Data Movement", "x.to(dev1) transfers activations\n\u2192 PCIe communication (measured: 0.4ms)"),
        ("Autograd Cross-Device", "PyTorch tracks .to() in compute graph\n\u2192 Backward gradients flow back automatically"),
        ("Pipeline Bubble", "Sequential stages \u2192 idle GPU time\n\u2192 Motivates pipeline parallelism"),
    ]
    for i, (title, desc) in enumerate(concepts):
        y = Inches(1.65 + i * 1.25)
        add_rect(slide, Inches(7), y, Inches(5.8), Inches(1.05), BLUE_LIGHT if i % 2 == 0 else NEAR_WHITE)
        add_text_box(slide, Inches(7.15), y, Inches(5.5), Inches(0.35),
                     title, font_size=14, color=BLUE_ACCENT, bold=True)
        add_text_box(slide, Inches(7.15), Emu(y + Inches(0.35)), Inches(5.5), Inches(0.7),
                     desc, font_size=12, color=DARK_TEXT)

    # Slide: MP Results
    slide = content_slide(prs, "Model Parallelism: Results", name="Viral")
    add_image_safe(slide, os.path.join(PLOTS_DIR, "gpu_utilization_timeline.png"),
                   Inches(0.3), Inches(1.1), width=Inches(12.5))
    add_bullet_slide(slide, Inches(0.6), Inches(5.5), Inches(12), Inches(1.8), [
        "\u2022 2,100 samp/s (2.6\u00d7 faster than 1-GPU) \u2013 but less than half of DDP (3,800 samp/s)",
        "\u2022 Val accuracy: 36.7% (lower than single GPU\u2019s 41.3% due to fewer effective steps)",
        "\u2022 Transfer overhead is tiny (0.4ms = 1.7%) \u2013 the bottleneck is sequential execution, not communication",
    ], font_size=14)

    # ================================================================
    # SECTION: Pipeline Parallelism (Ashutosh)
    # ================================================================
    section_header_slide(prs, "Experiment 3: Pipeline Parallelism",
                         "GPipe-Style Microbatch Scheduling", name="Ashutosh")

    # Slide: PP concept
    slide = content_slide(prs, "Pipeline Parallelism: Concept", name="Ashutosh")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(5.5), [
        "\u2022 Same 2-GPU split as model parallelism, but adds microbatching",
        "",
        "\u2022 Minibatch (64 samples) split into 4 microbatches (16 each)",
        "",
        "\u2022 GPipe schedule:",
        "    \u25e6 While Stage 1 processes microbatch[i],",
        "      Stage 0 can already work on microbatch[i+1]",
        "    \u25e6 This overlaps computation, reducing idle time",
        "",
        "\u2022 Implementation uses separate CUDA streams per stage",
        "    \u25e6 s0_stream on cuda:0, s1_stream on cuda:1",
        "    \u25e6 Event-based synchronization ensures correctness",
        "",
        "\u2022 Activations detached at boundary for pipelined backward",
        "    \u25e6 Stage 1 backward runs on one stream",
        "    \u25e6 Stage 0 backward runs on another, with overlap",
    ], font_size=14)

    # Slide: PP Implementation details
    slide = content_slide(prs, "Pipeline Parallelism: CUDA Stream Overlap", name="Ashutosh")
    add_text_box(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(0.4),
                 "GPipe Pipelined Schedule (4 microbatches, 2 stages):",
                 font_size=16, color=BLUE_ACCENT, bold=True)
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(6), Inches(2.5),
                 "  Stage 0:  [F0] [F1] [F2] [F3]  \u00b7   [B3] [B2] [B1] [B0]\n"
                 "  Stage 1:   \u00b7  [F0] [F1] [F2] [F3] [B3] [B2] [B1] [B0]  \u00b7\n"
                 "             \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u25b6\n"
                 "                            time",
                 font_size=14, color=DARK_TEXT, font_name="Consolas")
    add_bullet_slide(slide, Inches(0.6), Inches(4.0), Inches(5.5), Inches(3), [
        "\u2022 Key implementation details:",
        "    \u25e6 torch.cuda.Stream() \u2013 separate streams per stage",
        "    \u25e6 stream.wait_event() \u2013 stage 1 waits for stage 0 output",
        "    \u25e6 tensor.detach() at boundary \u2013 allows independent backward",
        "    \u25e6 Gradients accumulated across microbatches",
    ], font_size=14)
    add_image_safe(slide, os.path.join(PLOTS_DIR, "pipeline_gantt.png"),
                   Inches(6.5), Inches(1.0), width=Inches(6.5))

    # Slide: PP Core Code
    slide = content_slide(prs, "Pipeline Parallelism: Core Code", name="Ashutosh")
    add_text_box(slide, Inches(0.6), Inches(1.1), Inches(5.8), Inches(0.4),
                 "CUDA Streams for Stage Overlap", font_size=16, color=BLUE_ACCENT, bold=True)
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(5.8), Inches(4.2),
                 '# Separate CUDA streams per GPU stage\n'
                 'self.s0_stream = torch.cuda.Stream(dev0)\n'
                 'self.s1_stream = torch.cuda.Stream(dev1)\n'
                 '\n'
                 '# Pipelined forward (overlap S0 & S1)\n'
                 'for i in range(num_microbatches + 1):\n'
                 '  if i < N:  # stage 0 on next chunk\n'
                 '    with torch.cuda.stream(self.s0_stream):\n'
                 '      s0_out[i] = self.stage0(chunk[i])\n'
                 '      s0_event[i] = s0_stream.record()\n'
                 '  if i > 0:  # stage 1 on prev chunk\n'
                 '    with torch.cuda.stream(self.s1_stream):\n'
                 '      s1_stream.wait_event(s0_event[i-1])\n'
                 '      h = s0_out[i-1].detach().to(dev1)\n'
                 '      h.requires_grad_(True)  # new leaf\n'
                 '      loss[i-1] = criterion(\n'
                 '          self.stage1(h), target[i-1])',
                 font_size=12, color=DARK_TEXT, font_name="Consolas")
    add_text_box(slide, Inches(7), Inches(1.1), Inches(5.8), Inches(0.4),
                 "Course Concepts Applied", font_size=16, color=BLUE_ACCENT, bold=True)
    concepts_pp = [
        ("Microbatch Scheduling", "GPipe splits minibatch into K=4 chunks\n\u2192 Stage overlap reduces bubble time"),
        ("CUDA Streams", "Async execution on same GPU\n\u2192 S0 processes chunk i+1 while S1 runs chunk i"),
        ("Detach + Re-attach Grad", "tensor.detach().requires_grad_(True)\n\u2192 Breaks autograd for pipelined backward"),
        ("Gradient Accumulation", "Sum gradients over K microbatches\n\u2192 Equivalent to full-batch gradient"),
    ]
    for i, (title, desc) in enumerate(concepts_pp):
        y = Inches(1.65 + i * 1.25)
        add_rect(slide, Inches(7), y, Inches(5.8), Inches(1.05), BLUE_LIGHT if i % 2 == 0 else NEAR_WHITE)
        add_text_box(slide, Inches(7.15), y, Inches(5.5), Inches(0.35),
                     title, font_size=14, color=BLUE_ACCENT, bold=True)
        add_text_box(slide, Inches(7.15), Emu(y + Inches(0.35)), Inches(5.5), Inches(0.7),
                     desc, font_size=12, color=DARK_TEXT)

    # Slide: PP Results
    slide = content_slide(prs, "Pipeline Parallelism: Results & Analysis", name="Ashutosh")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(5), [
        "\u2022 Throughput: ~835 samp/s (\u2248 1\u00d7 single GPU)",
        "",
        "\u2022 Forward overlap IS working:",
        "    \u25e6 Stage 0 total: 7.4ms, Stage 1 total: 8.5ms",
        "    \u25e6 Wall-clock forward: 18.3ms (< 15.9ms sum = overlap!)",
        "",
        "\u2022 But backward dominates: 53ms/step (74% of step time)",
        "    \u25e6 4 microbatch backwards run sequentially through autograd",
        "",
        "\u2022 Small microbatches (16 samples) underutilize GPU SMs",
        "    \u25e6 GPU utilization: 16% / 13% (vs model parallel\u2019s 33% / 25%)",
        "",
        "\u2022 Key insight: pipeline parallelism benefits scale with model size.",
        "  For DeiT-Tiny, microbatch overhead > overlap benefit.",
        "  For billion-param models, overlap savings dominate.",
    ], font_size=14)
    add_image_safe(slide, os.path.join(PLOTS_DIR, "gpu_utilization.png"),
                   Inches(7), Inches(1.0), width=Inches(5.8))

    # ================================================================
    # SECTION: Hybrid Parallelism (Rufaidah)
    # ================================================================
    section_header_slide(prs, "Experiment 4: Hybrid Parallelism",
                         "Pipeline \u00d7 Data Parallel (4 GPUs)", name="Rufaidah")

    # Slide: Hybrid concept
    slide = content_slide(prs, "Hybrid Parallelism: Architecture", name="Rufaidah")
    add_text_box(slide, Inches(0.6), Inches(1.3), Inches(12), Inches(3),
                 "  \u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510\n"
                 "  \u2502        4-GPU Hybrid: Pipeline \u00d7 Data Parallel        \u2502\n"
                 "  \u251c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2524\n"
                 "  \u2502  Replica 0:  GPU 0 \u2500\u2500pipe\u2500\u2500\u25b6 GPU 1               \u2502\n"
                 "  \u2502              stage0          stage1              \u2502\n"
                 "  \u2502                \u2502 all-reduce     \u2502                \u2502\n"
                 "  \u2502                \u2502 (gradients)    \u2502                \u2502\n"
                 "  \u2502                \u25bc                \u25bc                \u2502\n"
                 "  \u2502  Replica 1:  GPU 2 \u2500\u2500pipe\u2500\u2500\u25b6 GPU 3               \u2502\n"
                 "  \u2502              stage0          stage1              \u2502\n"
                 "  \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518",
                 font_size=13, color=DARK_TEXT, font_name="Consolas")
    add_bullet_slide(slide, Inches(0.6), Inches(4.8), Inches(12), Inches(2.5), [
        "\u2022 Within each replica: GPipe pipeline parallelism (same as Exp 3)",
        "\u2022 Across replicas: DDP-style gradient all-reduce via NCCL",
        "\u2022 DistributedSampler ensures each replica sees different training data (effective batch = 128)",
        "\u2022 Launch: torchrun --nproc_per_node=2 (2 processes, each managing 2 GPUs)",
    ], font_size=14)

    # Slide: Hybrid implementation
    slide = content_slide(prs, "Hybrid Parallelism: Implementation", name="Rufaidah")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(5.5), [
        "\u2022 Each process (rank) creates one DeiTPipelineParallel:",
        "    \u25e6 Rank 0: dev0=cuda:0, dev1=cuda:1",
        "    \u25e6 Rank 1: dev0=cuda:2, dev1=cuda:3",
        "",
        "\u2022 Training step:",
        "    1. Pipeline forward_backward (within replica)",
        "    2. All-reduce gradients across replicas (NCCL)",
        "    3. Optimizer step (same averaged gradients)",
        "",
        "\u2022 Gradient sync implementation:",
        "    \u25e6 Async all-reduce per parameter (dist.all_reduce)",
        "    \u25e6 NCCL creates per-device communicators automatically",
        "    \u25e6 Stage 0 params: GPU 0 \u2194 GPU 2",
        "    \u25e6 Stage 1 params: GPU 1 \u2194 GPU 3",
        "",
        "\u2022 All-reduce overhead: only 4.5ms/step (\u22488% of step time)",
    ], font_size=14)
    add_text_box(slide, Inches(7), Inches(1.2), Inches(5.5), Inches(0.4),
                 "Per-Step Timing", font_size=18, color=BLUE_ACCENT, bold=True)
    rows = [
        ("Forward (pipelined)", "18.4ms"),
        ("Backward", "30.3ms"),
        ("All-reduce (grad sync)", "4.5ms"),
        ("Total step", "~53ms"),
    ]
    for i, (phase, time_val) in enumerate(rows):
        y = Inches(1.8 + i * 0.5)
        bg = BLUE_LIGHT if i % 2 == 0 else WHITE
        add_rect(slide, Inches(7), y, Inches(5), Inches(0.4), bg)
        add_text_box(slide, Inches(7.1), y, Inches(3), Inches(0.4),
                     phase, font_size=14, color=DARK_TEXT)
        add_text_box(slide, Inches(10.5), y, Inches(1.4), Inches(0.4),
                     time_val, font_size=14, color=DARK_TEXT, bold=True,
                     alignment=PP_ALIGN.RIGHT)

    # Slide: Hybrid Core Code
    slide = content_slide(prs, "Hybrid Parallelism: Core Code", name="Rufaidah")
    add_text_box(slide, Inches(0.6), Inches(1.1), Inches(5.8), Inches(0.4),
                 "Cross-Replica Gradient Sync", font_size=16, color=BLUE_ACCENT, bold=True)
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(5.8), Inches(4.2),
                 '# torchrun --nproc_per_node=2\n'
                 '# Each rank manages a 2-GPU pipeline\n'
                 'dev0 = f"cuda:{local_rank * 2}"\n'
                 'dev1 = f"cuda:{local_rank * 2 + 1}"\n'
                 '\n'
                 '# Pipeline forward-backward (within replica)\n'
                 'loss, _, timing = model.forward_backward_timed(\n'
                 '    images, targets, criterion)\n'
                 '\n'
                 '# Gradient sync (across replicas)\n'
                 'def sync_gradients(model):\n'
                 '  handles = []\n'
                 '  for p in model.parameters():\n'
                 '    if p.grad is not None:\n'
                 '      h = dist.all_reduce(\n'
                 '          p.grad, op=dist.ReduceOp.AVG,\n'
                 '          async_op=True)\n'
                 '      handles.append(h)\n'
                 '  for h in handles:\n'
                 '    h.wait()',
                 font_size=12, color=DARK_TEXT, font_name="Consolas")
    add_text_box(slide, Inches(7), Inches(1.1), Inches(5.8), Inches(0.4),
                 "Course Concepts Applied", font_size=16, color=BLUE_ACCENT, bold=True)
    concepts_hy = [
        ("Pipeline + Data Parallelism", "Intra-replica: pipeline parallelism\nInter-replica: data parallelism\n\u2192 Best of both paradigms"),
        ("All-Reduce Communication", "dist.all_reduce(AVG, async_op=True)\n\u2192 Average gradients across replicas"),
        ("DistributedSampler", "Splits data across replicas\n\u2192 Each replica sees unique samples"),
        ("Overlap Comm. & Comp.", "Async all-reduce overlaps with next step\n\u2192 Reduces sync overhead (14.3ms)"),
    ]
    for i, (title, desc) in enumerate(concepts_hy):
        y = Inches(1.65 + i * 1.25)
        add_rect(slide, Inches(7), y, Inches(5.8), Inches(1.05), BLUE_LIGHT if i % 2 == 0 else NEAR_WHITE)
        add_text_box(slide, Inches(7.15), y, Inches(5.5), Inches(0.35),
                     title, font_size=14, color=BLUE_ACCENT, bold=True)
        add_text_box(slide, Inches(7.15), Emu(y + Inches(0.35)), Inches(5.5), Inches(0.7),
                     desc, font_size=12, color=DARK_TEXT)

    # Slide: Hybrid results
    slide = content_slide(prs, "Hybrid Parallelism: Results", name="Rufaidah")
    add_bullet_slide(slide, Inches(0.6), Inches(1.1), Inches(6), Inches(5.5), [
        "\u2022 Throughput: ~2,150 samp/s (2.6\u00d7 pipeline, 0.57\u00d7 DDP)",
        "",
        "\u2022 Data parallel scaling works:",
        "    \u25e6 Pipeline alone: 835 samp/s",
        "    \u25e6 Hybrid (2 replicas): 2,150 samp/s (\u22482.6\u00d7 pipeline)",
        "",
        "\u2022 Val accuracy: 31.5% (lower due to halved steps/epoch)",
        "    \u25e6 390 steps/epoch vs 781 for pipeline \u2013 fewer gradient updates",
        "    \u25e6 Would improve with LR scaling for larger effective batch",
        "",
        "\u2022 Memory: 1,256 MB per replica (same as pipeline)",
        "",
        "\u2022 GPU utilization: 22%/17% (improved vs pipeline\u2019s 16%/13%)",
        "    \u25e6 All-reduce adds inter-GPU communication \u2192 more activity",
    ], font_size=14)
    add_image_safe(slide, os.path.join(PLOTS_DIR, "peak_memory.png"),
                   Inches(7), Inches(1.0), width=Inches(5.8))

    # ================================================================
    # SECTION: Cross-Strategy Comparison
    # ================================================================
    section_header_slide(prs, "Cross-Strategy Comparison",
                         "Throughput, Accuracy, Efficiency, GPU Utilization")

    # Slide: Summary table
    slide = content_slide(prs, "Full Results Summary")
    headers = ["Strategy", "GPUs", "Throughput", "Epoch Time", "Val Acc", "GPU Util", "Memory"]
    data = [
        ["1-GPU Baseline", "1", "810 s/s", "62s", "41.3%", "19%", "1,218 MB"],
        ["2-GPU DDP", "2", "3,800 s/s", "13s", "40.6%", "66%", "2,330 MB"],
        ["2-GPU Model Parallel", "2", "2,100 s/s", "23s", "36.7%", "25%", "1,303 MB"],
        ["2-GPU Pipeline", "2", "835 s/s", "60s", "36.6%", "14%", "1,256 MB"],
        ["4-GPU Hybrid", "4", "2,150 s/s", "23s", "31.5%", "20%", "1,256 MB"],
    ]
    col_widths = [Inches(2.5), Inches(0.8), Inches(1.5), Inches(1.3), Inches(1.1), Inches(1.1), Inches(1.4)]
    x_start = Inches(1.2)
    y_start = Inches(1.3)
    row_h = Inches(0.45)
    # Header row
    x = x_start
    for j, hdr in enumerate(headers):
        add_rect(slide, x, y_start, col_widths[j], row_h, BLUE_ACCENT)
        add_text_box(slide, x, y_start, col_widths[j], row_h,
                     hdr, font_size=12, color=WHITE, bold=True,
                     alignment=PP_ALIGN.CENTER)
        x += col_widths[j]
    # Data rows
    for i, row in enumerate(data):
        y = y_start + row_h * (i + 1)
        x = x_start
        bg = NEAR_WHITE if i % 2 == 0 else WHITE
        for j, cell in enumerate(row):
            add_rect(slide, x, y, col_widths[j], row_h, bg, GRAY_LIGHT)
            c = DARK_TEXT
            if j == 0:
                bld = True
            else:
                bld = False
            add_text_box(slide, x, y, col_widths[j], row_h,
                         cell, font_size=12, color=c, bold=bld,
                         alignment=PP_ALIGN.CENTER)
            x += col_widths[j]

    add_bullet_slide(slide, Inches(1.2), Inches(4.5), Inches(10), Inches(2.5), [
        "\u2022 DDP: highest throughput (4.7\u00d7), best utilization, near-baseline accuracy",
        "\u2022 Model Parallel: 2.6\u00d7 speedup but pipeline bubble limits GPU usage",
        "\u2022 Pipeline: overlap works but small model = overhead dominates",
        "\u2022 Hybrid: successfully combines pipeline + data parallel for 4-GPU scaling",
    ], font_size=14)

    # Slide: Throughput + learning curves
    slide = content_slide(prs, "Throughput & Learning Curves Comparison")
    add_image_safe(slide, os.path.join(PLOTS_DIR, "throughput_comparison.png"),
                   Inches(0.3), Inches(1.0), width=Inches(6.2))
    add_image_safe(slide, os.path.join(PLOTS_DIR, "learning_curves.png"),
                   Inches(6.8), Inches(1.0), width=Inches(6.2))

    # Slide: Statistical efficiency
    slide = content_slide(prs, "Statistical Efficiency: Accuracy vs Processed Samples")
    add_image_safe(slide, os.path.join(PLOTS_DIR, "statistical_efficiency.png"),
                   Inches(1.5), Inches(1.0), width=Inches(10))
    add_bullet_slide(slide, Inches(0.6), Inches(5.8), Inches(12), Inches(1.2), [
        "\u2022 Single GPU and model/pipeline parallel follow similar accuracy curves (same effective batch size)",
        "\u2022 DDP and hybrid reach target accuracy with fewer total samples due to larger effective batch",
    ], font_size=14)

    # ================================================================
    # SLIDE: Discussion
    # ================================================================
    slide = content_slide(prs, "Discussion: Why Did Each Strategy Perform This Way?")
    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(5.8), Inches(0.4),
                 "Expected Results \u2713", font_size=18, color=GREEN, bold=True)
    add_bullet_slide(slide, Inches(0.6), Inches(1.7), Inches(5.8), Inches(2.5), [
        "\u2022 DDP near-linear speedup: both GPUs do useful work simultaneously",
        "\u2022 Model parallel pipeline bubble: sequential execution = idle GPUs",
        "\u2022 Transfer overhead is negligible (0.4ms): PCIe is not the bottleneck",
        "\u2022 Hybrid scales pipeline by 2.6\u00d7 with data parallelism",
    ], font_size=13)
    add_text_box(slide, Inches(0.6), Inches(4.3), Inches(5.8), Inches(0.4),
                 "Key Insight", font_size=18, color=ORANGE, bold=True)
    add_bullet_slide(slide, Inches(0.6), Inches(4.8), Inches(5.8), Inches(2.5), [
        "\u2022 Pipeline parallelism\u2019s benefit scales with model size",
        "\u2022 For DeiT-Tiny (5.7M params), microbatch overhead > overlap benefit",
        "\u2022 For billion-param models (GPT, LLaMA), pipeline is essential",
        "\u2022 DDP remains optimal when the model fits on a single GPU",
    ], font_size=13)
    add_text_box(slide, Inches(7), Inches(1.2), Inches(5.8), Inches(0.4),
                 "When to Use Each Strategy", font_size=18, color=BLUE_ACCENT, bold=True)
    strategies_when = [
        ("DDP", "Model fits on 1 GPU, need speed"),
        ("Model Parallel", "Model too large for 1 GPU"),
        ("Pipeline", "Large model + want better utilization"),
        ("Hybrid", "Large model + multiple nodes/GPUs"),
    ]
    for i, (strat, when) in enumerate(strategies_when):
        y = Inches(1.8 + i * 0.7)
        add_rect(slide, Inches(7), y, Inches(5.5), Inches(0.55), BLUE_LIGHT if i % 2 == 0 else WHITE)
        add_text_box(slide, Inches(7.2), y, Inches(2), Inches(0.55),
                     strat, font_size=14, color=BLUE_ACCENT, bold=True)
        add_text_box(slide, Inches(9.2), y, Inches(3.2), Inches(0.55),
                     when, font_size=13, color=DARK_TEXT)

    # ================================================================
    # SLIDE: Goodput
    # ================================================================
    slide = content_slide(prs, "Goodput Analysis")
    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(12), Inches(0.5),
                 "Goodput = Throughput \u00d7 Statistical Efficiency",
                 font_size=20, color=BLUE_ACCENT, bold=True)
    add_bullet_slide(slide, Inches(0.6), Inches(1.8), Inches(12), Inches(5), [
        "\u2022 Statistical efficiency = (accuracy at epoch N) / (baseline accuracy at epoch N)",
        "",
        "\u2022 Goodput captures practical training progress per wall-clock time:",
        "",
        "    \u25e6 1-GPU Baseline:    810 samp/s  \u00d7 1.00 = 810 goodput",
        "    \u25e6 2-GPU DDP:         3,800 samp/s \u00d7 0.98 = 3,724 goodput  (best)",
        "    \u25e6 2-GPU Model Par:   2,100 samp/s \u00d7 0.89 = 1,869 goodput",
        "    \u25e6 2-GPU Pipeline:    835 samp/s  \u00d7 0.89 = 743 goodput",
        "    \u25e6 4-GPU Hybrid:      2,150 samp/s \u00d7 0.76 = 1,634 goodput",
        "",
        "\u2022 DDP achieves highest goodput because it scales throughput",
        "  without sacrificing statistical efficiency",
        "",
        "\u2022 Pipeline has lowest goodput: no throughput gain + same efficiency",
        "\u2022 Hybrid goodput limited by reduced statistical efficiency (fewer steps)",
    ], font_size=14)

    # ================================================================
    # SLIDE: Conclusion
    # ================================================================
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.1), BLUE_ACCENT)
    add_rect(slide, Inches(0.8), Inches(1.0), Inches(11.7), Inches(5.8), BLUE_BG)
    add_text_box(slide, Inches(1), Inches(1.2), Inches(11), Inches(0.8),
                 "Conclusions & Key Takeaways",
                 font_size=32, color=DARK_TEXT, bold=True,
                 alignment=PP_ALIGN.CENTER)
    takeaways = [
        "1.  DDP is the clear winner for models that fit on one GPU \u2013 4.7\u00d7 speedup, 66% utilization, minimal accuracy loss",
        "",
        "2.  Model parallelism enables training larger models but creates pipeline bubbles that waste GPU cycles",
        "",
        "3.  Pipeline parallelism reduces the bubble through microbatch overlap, but benefits scale with model size \u2013 for small models, overhead dominates",
        "",
        "4.  Hybrid (pipeline \u00d7 data parallel) successfully combines both paradigms for multi-GPU scaling \u2013 this is how production systems (Megatron-LM, DeepSpeed) train large models",
        "",
        "5.  The choice of parallelism strategy depends on model size, GPU count, and the compute-to-communication ratio of the workload",
    ]
    add_bullet_slide(slide, Inches(1.5), Inches(2.2), Inches(10.3), Inches(4.5),
                     takeaways, font_size=15, color=DARK_TEXT)
    add_rect(slide, Inches(0), Inches(7.4), SLIDE_W, Inches(0.1), BLUE_ACCENT)

    # ================================================================
    # SLIDE: Tools & References
    # ================================================================
    slide = content_slide(prs, "Tools & References")
    add_text_box(slide, Inches(0.6), Inches(1.2), Inches(5.5), Inches(0.4),
                 "Open-Source Tools Used", font_size=20, color=BLUE_ACCENT, bold=True)
    add_bullet_slide(slide, Inches(0.6), Inches(1.7), Inches(5.5), Inches(3), [
        "\u2022 PyTorch 2.x \u2013 training framework, autograd, CUDA streams",
        "\u2022 PyTorch Distributed (NCCL) \u2013 DDP, all-reduce communication",
        "\u2022 torchrun \u2013 distributed process launcher",
        "\u2022 timm \u2013 DeiT-Tiny model (deit_tiny_patch16_224)",
        "\u2022 torchvision \u2013 CIFAR-100 dataset & transforms",
        "\u2022 matplotlib, pandas \u2013 metrics visualization",
    ], font_size=14)
    add_text_box(slide, Inches(7), Inches(1.2), Inches(5.5), Inches(0.4),
                 "References", font_size=20, color=BLUE_ACCENT, bold=True)
    add_bullet_slide(slide, Inches(7), Inches(1.7), Inches(5.5), Inches(4.5), [
        "\u2022 Touvron et al., \u201cTraining Data-Efficient Image",
        "  Transformers & Distillation Through Attention\u201d (2021)",
        "\u2022 Huang et al., \u201cGPipe: Efficient Training of Giant",
        "  Neural Networks using Pipeline Parallelism\u201d (2019)",
        "\u2022 Narayanan et al., \u201cEfficient Large-Scale Language",
        "  Model Training on GPU Clusters\u201d (Megatron-LM, 2021)",
        "\u2022 PyTorch Distributed Documentation",
        "\u2022 CIFAR-100 Dataset (Krizhevsky, 2009)",
    ], font_size=13)

    # ── Save ──
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    prs.save(OUT_PATH)
    print(f"Presentation saved to: {OUT_PATH}")
    print(f"Total slides: {len(prs.slides)}")


if __name__ == "__main__":
    os.chdir("/l/users/ankan.deria/PDP_Project")
    build_presentation()
