# Mathematical formulation

This document defines the operations used by the selected architectures and benchmark. Shapes omit the batch dimension unless indicated. Paper-specific training settings and project adaptations are in [papers.md](papers.md) and [protocol.md](protocol.md).

## 1. Supervised four-class task

Training data are $\mathcal D=\{(I_i,y_i)\}_{i=1}^{N}$, with $y_i\in\{0,1,2,3\}$ in the fixed order brown spot, healthy, leaf blast, tungro. Each RGB image is resized to $224\times224\times3$. The network gives $p_\theta(y=c\mid I)$, and prediction is

$$\hat y=\arg\max_{c\in\{0,1,2,3\}}p_\theta(c\mid I).$$

The label is a condition of the supplied leaf, not a full agricultural diagnosis. The models have no unknown-class output.

## 2. Image preprocessing

Let $I(x,y,c)$ have integer coordinates and RGB intensity in $[0,255]$. Bilinear resize samples coordinate $(u,v)$ using four neighbors. For fractional coordinates $a=u-\lfloor u\rfloor$ and $b=v-\lfloor v\rfloor$,

$$I'(u,v,c)=(1-a)(1-b)I_{00}+a(1-b)I_{10}+(1-a)bI_{01}+abI_{11}.$$

### Gaussian smoothing (optional edge ablation, excluded from these results)

$$G_\sigma(x,y)=\frac{1}{2\pi\sigma^2}\exp\left(-\frac{x^2+y^2}{2\sigma^2}\right).$$

Discretize on an $11\times11$ window, normalize $K_{uv}=G_\sigma(u,v)/\sum_{a,b}G_\sigma(a,b)$ with $\sigma=1.5$, then apply

$$J(x,y)=\sum_{u=-5}^5\sum_{v=-5}^5 K_{uv}I_g(x-u,y-v).$$

Here $I_g\approx0.299R+0.587G+0.114B$. In the optional edge ablation this operation is applied to **both** models.

### Canny edge detection

Image derivatives are approximated by Sobel kernels,

$$S_x=\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix},\qquad S_y=S_x^T.$$

$$D_x=J*S_x,\quad D_y=J*S_y,\qquad M_2=\sqrt{D_x^2+D_y^2},\quad \phi=\operatorname{atan2}(D_y,D_x).$$

The implementation uses OpenCV Canny's default L1 magnitude $M_1=|D_x|+|D_y|$ rather than $M_2$. Non-maximum suppression retains local maxima along gradient direction. Strong edges exceed $T_h=150$; weak edges between $T_l=50$ and $T_h$ are retained only if connected to a strong edge via hysteresis. Other points become zero. The binary edge map is replicated across three channels. These threshold choices are project-specific.

### Backbone input normalization

For MobileNetV2, $x'=x/127.5-1$. For ResNet50, change RGB to BGR and subtract the ImageNet channel means:

$$x'=(B-103.939,\ G-116.779,\ R-123.68).$$

These pretrained-backbone conventions are applied after the same external image processing, and do not modify labels or splits.

## 3. Convolution and basic layers

A Keras 2D convolution (cross-correlation notation), output channel $o$:

$$Y_{i,j,o}=b_o+\sum_{u=0}^{K_h-1}\sum_{v=0}^{K_w-1}\sum_{c=1}^{C_{\rm in}}W_{u,v,c,o}X_{si+u-p_h,sj+v-p_w,c}.$$

For dilation $d$ the vertical dimension is

$$H_o=\left\lfloor\frac{H_i+2p_h-d(K_h-1)-1}{s}\right\rfloor+1,$$

and analogously for width. Asymmetric SAME padding is implemented by the framework.

ReLU: $f(x)=\max(0,x)$. ReLU6: $f_6(x)=\min(6,\max(0,x))$.

Batch normalization during training:

$$\mu_B=\frac1m\sum_i x_i,\quad \sigma_B^2=\frac1m\sum_i(x_i-\mu_B)^2,\quad \operatorname{BN}(x_i)=\gamma\frac{x_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}+\beta.$$

At inference, use saved moving statistics. Batch-normalization layers remain frozen in our fine-tuning protocol.

Global average pooling (GAP) for spatial feature map $U\in\mathbb R^{H\times W\times C}$:

$$z_c=\frac1{HW}\sum_{i=1}^{H}\sum_{j=1}^{W}U_{i,j,c}.$$

A fully connected layer computes $h=f(Wz+b)$. Dropout uses independent masks $m_i\sim\operatorname{Bernoulli}(1-q)$ and $h_i'=m_i h_i/(1-q)$ in training; at inference $h'=h$.

## 4. Model A: ResNet50

Residual learning estimates a residual function rather than a full mapping:

$$y=\operatorname{ReLU}(\mathcal F(x;\theta)+S(x)).$$

For a bottleneck branch (BN follows each convolution, ReLU follows the first two convolutions),

$$\mathcal F(x)=\operatorname{BN}_3(W_3*\operatorname{ReLU}(\operatorname{BN}_2(W_2*\operatorname{ReLU}(\operatorname{BN}_1(W_1*x))))).$$

$W_1$ is a $1\times1$ reduction, $W_2$ a $3\times3$ convolution, $W_3$ a $1\times1$ expansion; $S(x)=x$ for matching dimensions and a learned $1\times1$ projection plus BN otherwise. The Keras ResNet50 v1 bottleneck stage depths are 3, 4, 6, 3. After stem and stages, input 224x224 gives $U\in\mathbb R^{7\times7\times2048}$. Unlike the common pooled ResNet head, the selected author notebook uses **Flatten**:

$$v=\operatorname{vec}(U)\in\mathbb R^{100352},\qquad h=\operatorname{ReLU}(W_hv+b_h)\in\mathbb R^{256},$$

$$\ell=W_ch+b_c\in\mathbb R^{4}.$$

The flatten-to-256 dense layer alone has $100352\cdot256+256=25,690,368$ parameters at 224x224. This is one reason to benchmark actual file size.

## 5. Model B: DBLA-MobileNetV2

### Depthwise separable convolution

Standard convolution mixes spatial and channel dimensions together. Depthwise convolution applies one spatial filter to each input channel:

$$D_{i,j,c}=\sum_{u,v}K_{u,v,c}X_{si+u-p,sj+v-p,c}.$$

A $1\times1$ pointwise convolution mixes channels:

$$P_{i,j,o}=b_o+\sum_{c=1}^{C_i}V_{c,o}D_{i,j,c}.$$

For square kernel $k$, equal output size and depth multiplier one, ignoring biases,

$$P_{\rm full}=k^2C_iC_o,\qquad P_{\rm sep}=k^2C_i+C_iC_o,$$

$$\frac{P_{\rm sep}}{P_{\rm full}}=\frac1{C_o}+\frac1{k^2}.$$

The arithmetic ratio follows under the same spatial dimensions and assumptions.

### Inverted residual with linear bottleneck

For a block with expansion factor $t$ (typically 6), define

$$E=\operatorname{ReLU6}(\operatorname{BN}(W_e*_{1\times1}X)),\quad E\in\mathbb R^{H\times W\times tC_i},$$

$$D=\operatorname{ReLU6}(\operatorname{BN}(K_d*_{\rm depthwise}E)),$$

$$B=\operatorname{BN}(W_p*_{1\times1}D),\quad B\in\mathbb R^{H'\times W'\times C_o}.$$

Projection is linear after BN; it does not apply ReLU6. Output $Y=X+B$ only when stride is 1 and input/output dimensions match, otherwise $Y=B$. The first block has no expansion stage when $t=1$.

### Independent channel attention

For MobileNetV2 at 224x224, the shallow tensor tapped at block_5_add is $U_s\in\mathbb R^{28\times28\times32}$; the final tensor is $U_d\in\mathbb R^{7\times7\times1280}$. The author notebook comments on shallow channels are approximate; the actual Keras tensor is used.

Each branch $b\in\{s,d\}$ separately performs squeeze, excitation and scaling:

$$z^b_c=\frac{1}{H_bW_b}\sum_{i,j}U^b_{i,j,c},$$

$$a^b=\sigma(W^b_2\operatorname{ReLU}(W^b_1z^b+d^b_1)+d^b_2),\quad \sigma(t)=\frac1{1+e^{-t}},$$

$$\widetilde U^b_{i,j,c}=a^b_c U^b_{i,j,c}.$$

With reduction ratio $r=8$, bottleneck width $m_b=\max(1,\lfloor C_b/r\rfloor)$, $W_1^b\in\mathbb R^{m_b\times C_b}$, $W_2^b\in\mathbb R^{C_b\times m_b}$. The SE parameter count including biases is $2C_bm_b+m_b+C_b$. Gates lie between zero and one and recalibrate channels, not spatial disease masks.

### Dual-branch fusion and classification

$$g_d=\operatorname{GAP}(\widetilde U^d)\in\mathbb R^{1280},\quad g_s=\operatorname{GAP}(\widetilde U^s)\in\mathbb R^{32},$$

$$v=[g_d;g_s]\in\mathbb R^{1312},$$

$$h_1=\operatorname{Dropout}_{0.5}(\operatorname{ReLU}(W_1v+b_1))\in\mathbb R^{512},$$

$$h_2=\operatorname{Dropout}_{0.5}(\operatorname{ReLU}(W_2h_1+b_2))\in\mathbb R^{256},\qquad \ell=W_3h_2+b_3\in\mathbb R^{4}.$$

We preserve the official notebook's two dense hidden layers, 0.5 dropout and SE ratio 8. L2 regularization is used in its SE dense and hidden classification kernels ($\lambda=0.001$), but not the output dense kernel. Our output is four rather than five classes.

## 6. Softmax, objective and optimization

Stable softmax with logits $\ell$:

$$p_c=\frac{\exp(\ell_c-\max_j\ell_j)}{\sum_{k=1}^{4}\exp(\ell_k-\max_j\ell_j)}.$$

For a minibatch of size $B$, sparse categorical cross-entropy:

$$\mathcal L_{\rm CE}=-\frac1B\sum_{i=1}^B\log p_{i,y_i}.$$

For DBLA add kernel regularization $\mathcal L=\mathcal L_{\rm CE}+\lambda\sum_{j\in\mathcal R}\Vert W_j\Vert_F^2$ where $\mathcal R$ is the regularized layers. ResNet uses only task loss. The logit gradient for one sample is

$$\frac{\partial\mathcal L_i}{\partial\ell_{ic}}=p_{ic}-\mathbf1[y_i=c].$$

Backpropagation applies the chain rule to compute gradients for trainable parameters; frozen weights receive no optimizer update. Adam uses

$$g_t=\nabla_\theta\mathcal L_t,\quad m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$

$$\widehat m_t=\frac{m_t}{1-\beta_1^t},\quad\widehat v_t=\frac{v_t}{1-\beta_2^t},\qquad\theta_t=\theta_{t-1}-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.$$

This is the standard Adam expression; framework epsilon placement/details may vary. Keras defaults are $\beta_1=0.9,\beta_2=0.999,\epsilon=10^{-7}$. Both models use head learning rate $10^{-4}$ then fine-tuning $10^{-5}$, selected by common unregularized validation cross-entropy. This is a common project protocol, not each original paper's exact schedule.

## 7. Evaluation

Define confusion matrix $C_{ij}=\sum_n\mathbf1[y_n=i,\hat y_n=j]$ (rows actual, columns predicted). For class $c$:

$$TP_c=C_{cc},\quad FP_c=\sum_{i\ne c}C_{ic},\quad FN_c=\sum_{j\ne c}C_{cj},\quad TN_c=N-TP_c-FP_c-FN_c.$$

$$\operatorname{Accuracy}=\frac{\sum_c C_{cc}}{N},\quad P_c=\frac{TP_c}{TP_c+FP_c},\quad R_c=\frac{TP_c}{TP_c+FN_c},$$

$$F1_c=\frac{2P_cR_c}{P_c+R_c}.$$

Undefined ratios are reported as zero. Macro averages treat the four classes equally:

$$P_{\rm macro}=\frac14\sum_c P_c,\quad R_{\rm macro}=\frac14\sum_c R_c,\quad F1_{\rm macro}=\frac14\sum_c F1_c.$$

F1 macro is the mean of individual F1 values, not the harmonic mean of macro precision and recall. Log loss is held-out cross-entropy (no regularization term).

For paired predictions from identical test images let $b$ be A-correct/B-wrong and $c$ B-correct/A-wrong. Under the exact McNemar null, $B\mid b+c\sim\operatorname{Binomial}(b+c,0.5)$; use a two-sided exact binomial p-value. If $b+c=0$, $p=1$. The paired accuracy difference is $(b-c)/N$. This assumes independent pairs; duplicate or plant-correlated samples weaken inference.

### Compute, storage and latency

A convolution with groups $g$ has $C_o(k_h k_w C_i/g + 1)$ parameters including bias (omit $+1$ when no bias). Dense parameters are $(n_i+1)n_o$. BN includes two learned parameters and two moving statistics per channel when scale/center are enabled. Total parameter count includes both trainable and frozen parameters and BN statistics.

$$\operatorname{MAC}_{\rm conv}=H_oW_oC_o k_hk_w C_i/g,\qquad\operatorname{MAC}_{\rm dense}=n_in_o.$$

For depthwise conv, $\operatorname{MAC}=H_oW_oC_o k_hk_w$. Approximate conv/dense-only FLOPs $=2\sum\operatorname{MAC}$ (one multiplication and one addition counted separately). This does not count every operation, and paper FLOP conventions may differ.

FP32 raw weight storage estimate is $4P$ bytes, where $P$ counts parameters. The actual serialized .keras file is measured because metadata and optimizer state may add overhead. Time each synchronized, traced single-image CPU forward call after warmups:

$$t_i=1000(t^{\rm end}_i-t^{\rm start}_i)\ {\rm ms},\quad t_{50}=\operatorname{median}(t_i),\quad t_{95}=Q_{0.95}(t_i).$$

Report both median and p95. Approximate serial throughput for this scope is $1000/t_{50}$ images/s, not API or device throughput.

## 8. Grad-CAM interpretability

For class logit $\ell_c$ and chosen convolutional feature maps $A^k\in\mathbb R^{H\times W}$, use

$$\alpha_k^c=\frac1{HW}\sum_{i,j}\frac{\partial\ell_c}{\partial A^k_{ij}},\qquad L^c_{\rm GradCAM}=\operatorname{ReLU}\left(\sum_k\alpha_k^c A^k\right).$$

Normalize by the maximum when positive, otherwise return zeros. Upsampling to original image dimensions is a visualization step. Our chosen layers are conv5_block3_out (ResNet50) and out_relu (DBLA deep path); the DBLA heatmap does not independently isolate the shallow branch. Heatmaps are class-sensitive explanations, not ground-truth segmentations. LIME and Grad-CAM++ are described in Paper A but not implemented in this benchmark.

## 9. Duplicate screening

For an EXIF-corrected grayscale image resized to 9x8, define bits $h_{8i+j}=\mathbf1[I_{i,j}>I_{i,j+1}]$. Hamming distance $d(h,h')=\sum_{k=1}^{64}\mathbf1[h_k\ne h'_k]$. Threshold $d\le3$ indicates candidates for shared groups or cross-label manual review. The exact hash operates over decoded RGB pixels and image size. This heuristic cannot guarantee detection of all transformed or same-plant images.

## Reference mapping
For provenance of ResNet residual blocks, MobileNet inverted residuals, SE attention, Grad-CAM, Canny, Adam, and both research pipelines, see [papers.md](papers.md). Implementation mapping: models.py (Sections 3–6), preprocessing.py (2), train.py (6), evaluate.py/compare.py (7), inference.py (8), data.py (9).

## 10. Additional evaluation quantities (audited protocol v2)

Balanced accuracy equals the mean recall over the four classes. The multiclass Brier score is the mean squared distance between the prediction probability vector and the one-hot target:

$$\mathrm{Brier}=N^{-1}\sum_i\sum_c(p_{ic}-\mathbf{1}[y_i=c])^2.$$

For confidence $q_i=\max_c p_{ic}$, divide [0,1] into 15 equal-width bins. Let $B_m$ be test inputs in bin $m$, $a_m$ their empirical accuracy, and $q_m$ their mean confidence. Empty bins contribute zero:

$$\mathrm{ECE}=\sum_{m=1}^{15}\frac{|B_m|}{N}|a_m-q_m|.$$

One-vs-rest ROC AUC for each class is the area under the true-positive versus false-positive rate curve obtained by varying its probability threshold; macro AUC is the arithmetic mean of its four class-wise areas. Class imbalance motivates macro metrics. Confidence is not equivalent to clinical/agronomic certainty.

For paired group-bootstrap inference, within each class sample the detected image groups with replacement, retaining all paired predictions in each sampled group. Form each model's resampled confusion matrix, compute accuracy and macro F1, and take the 2.5th and 97.5th percentiles across 2,000 paired resamples. For model difference $\Delta$, compute the difference inside each bootstrap replicate. The bootstrap assumes independence across detected groups, which is not assured when plant/site metadata is absent.

Training objective and checkpoint selection differ deliberately: Keras optimizes cross-entropy plus any architecture-specific L2 penalty; the common checkpoint-selection metric is **unregularized** validation cross-entropy. This avoids conflating penalty magnitude with predictive validation fit.

## 11. Additional implementation-specific details

Training-only augmentation applies a random horizontal reflection
`x' = W - 1 - x` with probability 1/2 and a random rotation angle
`theta ~ Uniform(-0.06 × 2π, +0.06 × 2π)` (approximately ±21.6 degrees),
with bilinear sampling and Keras default reflected border fill. Rotation around
the image center uses the 2×2 matrix

$$R_\theta=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}.$$

The ResNet stem uses max pooling, for which
$Y_{i,j,c}=\max_{(u,v)\in\Omega} X_{si+u-p,sj+v-p,c}$ over the kernel
window. Padding/strides follow the Keras Applications model.

Keras Adam's implementation uses the uncorrected moments and incorporates
bias correction into the scalar learning rate:
$\alpha_t=\eta\sqrt{1-\beta_2^t}/(1-\beta_1^t)$,
$\theta_t=\theta_{t-1}-\alpha_t m_t/(\sqrt{v_t}+\epsilon)$.
This epsilon placement differs slightly from the pedagogical bias-corrected
form above. The validation-selection criterion is
$\arg\min_e \mathcal L_{\rm CE}^{\rm val}(\theta_e)$ over committed epochs;
the held-out test set is never used for selection.

For class-wise ROC AUC, $\mathrm{TPR}(\tau)=TP(\tau)/(TP(\tau)+FN(\tau))$,
$\mathrm{FPR}(\tau)=FP(\tau)/(FP(\tau)+TN(\tau))$ for threshold $\tau$
on the class probability. $\mathrm{AUC}=\int_0^1\mathrm{TPR}(u)du$
where $u=\mathrm{FPR}$, evaluated via trapezoidal interpolation; the report
averages these four areas equally.
