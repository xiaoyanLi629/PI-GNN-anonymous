# PI-GNN Architecture Diagram Generation Prompt

## For AI Image Generation Models (Midjourney / DALL-E / Stable Diffusion / Ideogram / Leonardo AI)

---

## 🎨 Main Prompt (English - Detailed Version)

```
Create a professional scientific architecture diagram for a deep learning model called "PI-GNN" (Prior-Informed Graph Neural Network) for link prediction in graphs.

**Overall Layout:**
- Horizontal flow from left to right
- Clean white background with subtle grid pattern
- Modern flat design style with soft shadows
- Color scheme: Deep navy blue (#1E3A5F) for main modules, Crimson red (#C41E3A) for innovation highlights, Sea green (#2E8B57) for data flow, Gold (#DAA520) for emphasis

**Left Section - INPUTS (3 stacked rounded rectangles):**
1. Top box: "Node Features X" with matrix icon, labeled "X ∈ ℝ^(N×F)", light blue fill (#E3F2FD)
2. Middle box: "Adjacency Matrix A" with grid/network icon, labeled "A ∈ ℝ^(N×N)", light blue fill
3. Bottom box: "Prior Matrices P" with layered squares icon, labeled "P_k ∈ ℝ^(N×N)", light blue fill

**Center Section - ENCODER (large rounded rectangle containing):**
- Title: "Encoder" at top
- Inside, show 3 stacked layers, each containing:
  
  a) **D-LPW Module** (highlighted with golden border, marked with ★):
     - Small box "Feature Aggregator (MLP)" 
     - Arrow pointing to "Weight Generator"
     - Arrow to "Softmax(·/τ)" 
     - Output: "α = [α₀, α₁, ..., αₖ]" (weight vector)
     - Formula below: "A_combined = Σ αₖ · Pₖ"
     - Fill color: Light green (#E8F5E9)
  
  b) **Diffusion Convolution** block:
     - Icon showing bidirectional arrows on a small graph
     - Text: "Bidirectional Random Walk"
     - Formula: "H' = Σ (D⁻¹A)ᵏ X Wₖ"
     - Fill color: Light amber (#FFF8E1)
  
  c) **Normalization** block:
     - "LayerNorm + ReLU + Dropout"
     - Residual connection arrow looping back
     - Fill color: Light gray (#F5F5F5)

- Label "×3 Layers" on the side with a bracket

**Right-Top Section - PRIOR DISTILLATION (highlighted with ★):**
- Rounded rectangle with light green fill (#E8F5E9)
- Title: "Prior Distillation"
- Icon: Two overlapping distributions
- Formula: "L_PD = KL(P_prior || P_learned)"
- Dashed arrow connecting from encoder

**Right-Center Section - DECODER:**
- Rounded rectangle with light pink fill (#FCE4EC)
- Title: "Edge Decoder (MLP)"
- Show: "[z_i, z_j, z_i⊙z_j, |z_i-z_j|]" as input
- Arrow pointing to "σ(MLP(·))"
- Output: "Edge Scores"

**Bottom Section - LOSS:**
- Wide rounded rectangle spanning bottom
- Light purple fill (#F3E5F5)
- Formula: "L_total = L_BCE(ŷ, y) + λ · L_PD"
- Arrows pointing up from both decoder and prior distillation

**Arrows and Flow:**
- Thick arrows (3px) showing main data flow
- Dashed arrows for loss connections
- Curved arrows for residual connections
- Arrow colors: Dark gray (#333333) for main flow, colored for special connections

**Typography:**
- Title font: Bold sans-serif, 24pt
- Module names: Semi-bold, 14pt
- Formulas: Italic serif (Times-like), 12pt
- Labels: Regular, 10pt

**Additional Elements:**
- Small "★" symbols next to D-LPW and Prior Distillation to mark innovations
- Subtle drop shadows on all boxes (2px offset, 10% opacity)
- Rounded corners (radius: 8px) on all rectangles
- Thin border (1.5px) on all modules

**Style Keywords:**
Scientific illustration, technical diagram, neural network architecture, clean vector graphics, publication quality, Nature/Science journal style, infographic, data visualization, machine learning diagram, graph neural network

**Aspect Ratio:** 16:9 or 3:2 (landscape)
**Resolution:** High resolution, 4K quality
```

---

## 🎨 Simplified Prompt (Short Version)

```
Professional scientific architecture diagram of PI-GNN deep learning model for graph link prediction. Horizontal flow layout with: LEFT - three input boxes (Node Features, Adjacency Matrix, Prior Matrices) in light blue; CENTER - large Encoder block containing D-LPW module (highlighted in green with star), Diffusion Convolution, and LayerNorm stacked 3 times; RIGHT - Prior Distillation module (green with star) and Edge Decoder (pink); BOTTOM - Loss function box. Clean white background, modern flat design, soft shadows, navy blue and crimson color scheme, mathematical formulas, publication quality, Nature journal style, 16:9 aspect ratio, 4K resolution.
```

---

## 🎨 Midjourney Specific Prompt

```
/imagine prompt: Scientific architecture diagram of PI-GNN neural network model, horizontal flowchart layout, left side showing three stacked input boxes (Node Features X, Adjacency Matrix A, Prior Matrices P) in light blue (#E3F2FD), center showing large Encoder module with D-LPW block highlighted in green (#E8F5E9) with golden star marker, Diffusion Convolution in amber (#FFF8E1), three stacked layers with residual connections, right side showing Prior Distillation module in green and Edge Decoder in pink (#FCE4EC), bottom showing Loss function in purple (#F3E5F5), mathematical formulas (α = softmax(Wh/τ), KL divergence), clean white background with subtle grid, modern flat design, soft drop shadows, navy blue (#1E3A5F) and crimson (#C41E3A) accent colors, publication quality, Nature Science journal style, technical illustration, vector graphics style --ar 16:9 --v 6 --style raw --q 2
```

---

## 🎨 DALL-E 3 Specific Prompt

```
Create a professional scientific architecture diagram for a deep learning model called PI-GNN (Prior-Informed Graph Neural Network). 

The diagram should have a clean horizontal flow from left to right on a white background:

LEFT SIDE: Three stacked rounded rectangles in light blue representing inputs - "Node Features X ∈ ℝ^(N×F)", "Adjacency Matrix A ∈ ℝ^(N×N)", and "Prior Matrices P_k".

CENTER: A large "Encoder" box containing three repeated layers. Each layer has:
- A "D-LPW Module" (Dynamic Learnable Prior Weighting) highlighted in light green with a golden star, showing "α = softmax(Wh/τ)" formula
- A "Diffusion Convolution" block in light amber showing bidirectional random walk
- "LayerNorm + ReLU + Dropout" with residual connection arrows

RIGHT SIDE: 
- "Prior Distillation" module in light green with star, showing "KL(P||Q)" formula
- "Edge Decoder (MLP)" in light pink, outputting "Edge Scores"

BOTTOM: Loss function box in light purple showing "L = BCE + λ·KL"

Use modern flat design with soft shadows, navy blue and crimson accents, mathematical notation, clean vector style suitable for academic publication in Nature or Science journals. High resolution, 16:9 aspect ratio.
```

---

## 🎨 Stable Diffusion / Leonardo AI Prompt

```
(masterpiece, best quality, professional illustration:1.3), scientific architecture diagram, deep learning neural network flowchart, 

(horizontal layout:1.2), white background with subtle grid pattern,

left section with three stacked rounded rectangles in light blue color showing "Node Features", "Adjacency Matrix", "Prior Matrices" with matrix icons,

center section large encoder box containing (D-LPW module highlighted in light green with golden star border:1.2), diffusion convolution block in amber color, layer normalization block, (three stacked layers with residual connections:1.1), mathematical formulas "α = softmax(Wh/τ)",

right section with prior distillation module in green, edge decoder MLP in pink color, 

bottom section loss function box in light purple "L = BCE + λ·KL",

(clean vector graphics style:1.3), (publication quality:1.2), Nature Science journal style, technical illustration, infographic design, soft drop shadows, navy blue (#1E3A5F) and crimson (#C41E3A) color scheme, modern flat design,

negative prompt: blurry, low quality, pixelated, 3d render, photorealistic, photograph, people, faces, animals, text errors, misspelling
```

---

## 🎨 中文版本 Prompt

```
创建一个专业的科学架构图，展示名为"PI-GNN"（先验信息图神经网络）的深度学习模型，用于图的链接预测任务。

整体布局：
- 从左到右的水平流程图
- 干净的白色背景，带有微妙的网格图案
- 现代扁平设计风格，带有柔和阴影
- 配色方案：深海军蓝(#1E3A5F)用于主模块，深红色(#C41E3A)用于创新亮点，海绿色(#2E8B57)用于数据流，金色(#DAA520)用于强调

左侧 - 输入部分（3个堆叠的圆角矩形）：
1. 顶部框："节点特征 X"，带矩阵图标，标注"X ∈ ℝ^(N×F)"，浅蓝色填充
2. 中间框："邻接矩阵 A"，带网格图标，标注"A ∈ ℝ^(N×N)"，浅蓝色填充
3. 底部框："先验矩阵 P"，带层叠方块图标，标注"P_k ∈ ℝ^(N×N)"，浅蓝色填充

中央 - 编码器部分（大型圆角矩形）：
- 包含3个堆叠层，每层包含：
  a) D-LPW模块（用金色边框高亮，标记★）：特征聚合器→权重生成器→Softmax，输出权重向量α，浅绿色填充
  b) 扩散卷积块：双向随机游走，浅琥珀色填充
  c) 归一化块：LayerNorm + ReLU + Dropout，带残差连接

右侧 - 先验蒸馏（标记★）和边解码器：
- 先验蒸馏：KL散度正则化，浅绿色填充
- 边解码器(MLP)：输出边预测分数，浅粉色填充

底部 - 损失函数：
- 公式：L_total = L_BCE + λ · L_PD

风格：科学插图，技术图表，神经网络架构，干净的矢量图形，出版质量，Nature/Science期刊风格
```

---

## 📐 Architecture Components Reference

| Component | Shape | Color | Border | Icon/Symbol |
|-----------|-------|-------|--------|-------------|
| Node Features | Rounded rect | #E3F2FD | #1E3A5F | Matrix grid |
| Adjacency Matrix | Rounded rect | #E3F2FD | #1E3A5F | Network nodes |
| Prior Matrices | Rounded rect | #E3F2FD | #1E3A5F | Stacked layers |
| D-LPW Module | Rounded rect | #E8F5E9 | #DAA520 (gold) | ★ star |
| Diffusion Conv | Rounded rect | #FFF8E1 | #1E3A5F | Bidirectional arrows |
| LayerNorm | Rounded rect | #F5F5F5 | #333333 | Loop arrow |
| Prior Distillation | Rounded rect | #E8F5E9 | #DAA520 (gold) | ★ star |
| Edge Decoder | Rounded rect | #FCE4EC | #1E3A5F | MLP layers |
| Loss Function | Wide rect | #F3E5F5 | #1E3A5F | Σ symbol |

---

## 🔑 Key Formulas to Include

1. **D-LPW Weighting:** `α(x) = softmax(W_α · h(x) / τ)`
2. **Combined Adjacency:** `A_combined = Σₖ αₖ · Pₖ`
3. **Diffusion Conv:** `H' = Σₖ (D⁻¹A)ᵏ X Wₖ`
4. **Prior Distillation:** `L_PD = KL(P_prior || P_learned)`
5. **Total Loss:** `L = L_BCE(ŷ, y) + λ · L_PD`

---

## 🎯 Tips for Best Results

1. **For Midjourney:** Use `--v 6 --style raw` for cleaner technical diagrams
2. **For DALL-E 3:** Be very specific about layout and positioning
3. **For Stable Diffusion:** Use ControlNet with a rough sketch for better layout control
4. **For Leonardo AI:** Use "Illustration" or "Graphic Design" presets
5. **General:** May need to generate multiple times and select the best result
6. **Post-processing:** Consider using vector editing software (Illustrator, Figma) to refine the AI-generated base

---

## 📝 Notes

- The ★ symbols should highlight the two main innovations: D-LPW and Prior Distillation
- Arrows should clearly show data flow direction
- Mathematical formulas should be legible but not overwhelming
- The overall style should match top-tier ML conference papers (ICML, NeurIPS, ICLR)
