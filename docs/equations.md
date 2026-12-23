# Equations of the image processing pipeline

The equations follow the order of the figures in `results/figures/report/` and describe what the code in
`src/` computes. $(x, y)$ is a pixel position and $\Omega$ is the set of all $N$ pixels of an image.
Symbols are explained below each equation; a symbol keeps its meaning within its section.

## 1. Color deconvolution (Figures 1 and 2)

Code: `src/preprocessing.py`. Source: Ruifrok & Johnston (2001).

### 1.1 Optical density (Beer–Lambert law)

$$
OD_c(x,y) = -\log_{10}\frac{I_c(x,y) + 1}{256}, \qquad c \in \{R, G, B\}
$$

- $I_c(x,y)$: intensity of channel $c$, 0 to 255
- $OD_c(x,y)$: optical density; 0 for white, about 2.41 for black
- $+1$ and $256$: avoid $\log(0)$ and keep white at exactly 0

The white level is assumed to be 255 in every channel and is not estimated from the image.

### 1.2 Stain matrix

$$
M =
\begin{bmatrix}
\mathbf{h} / \lVert \mathbf{h} \rVert \\
\mathbf{e} / \lVert \mathbf{e} \rVert \\
\mathbf{r} / \lVert \mathbf{r} \rVert
\end{bmatrix}
\approx
\begin{bmatrix}
0.6511 & 0.7012 & 0.2905 \\
0.0701 & 0.9914 & 0.1102 \\
-0.3321 & -0.0809 & 0.9398
\end{bmatrix},
\qquad
\mathbf{r} = \frac{\mathbf{h}}{\lVert \mathbf{h} \rVert} \times \frac{\mathbf{e}}{\lVert \mathbf{e} \rVert}
$$

- $\mathbf{h} = (0.65, 0.70, 0.29)$: optical density of hematoxylin in R, G, B
- $\mathbf{e} = (0.07, 0.99, 0.11)$: optical density of eosin in R, G, B
- $\mathbf{r}$: residual direction, orthogonal to both stains
- $\times$: cross product; $\lVert \cdot \rVert$: Euclidean length

### 1.3 Separation of the stains

$$
\mathbf{OD}(x,y) = \mathbf{C}(x,y)\, M
\quad \Longrightarrow \quad
\mathbf{C}(x,y) = \mathbf{OD}(x,y)\, M^{-1}
$$

- $\mathbf{OD} = (OD_R, OD_G, OD_B)$: row vector of optical densities of one pixel
- $\mathbf{C} = (C_H, C_E, C_{res})$: amounts of hematoxylin, eosin and residual
- $M^{-1}$: inverse of the stain matrix

### 1.4 Conversion to gray levels

$$
g_s(x,y) = \operatorname{round}\!\left(255 \cdot \min\!\left(\max\!\left(\tfrac{C_s(x,y)}{C_{max}},\, 0\right),\, 1\right)\right),
\qquad s \in \{H, E\}
$$

$$
g_{res}(x,y) = \operatorname{round}\!\left(127.5 \left(1 + \min\!\left(\max\!\left(\tfrac{C_{res}(x,y)}{C_{max}},\, -1\right),\, 1\right)\right)\right)
$$

- $g_H, g_E, g_{res}$: gray images, 0 to 255; bright = much stain. The figures show $255 - g_H$ and $255 - g_E$, so dark = much stain.
- $C_{max} = 1.0$: fixed stain amount for gray level 255, equal for all images
- The residual is a signed direction in color space, so 0 is mapped to the middle of the gray scale.

## 2. Tissue mask and Otsu threshold (Figure 3)

Code: `src/segmentation.py`. Source: Otsu (1979).

### 2.1 Luminance

$$
Y(x,y) = 0.299\, I_R(x,y) + 0.587\, I_G(x,y) + 0.114\, I_B(x,y)
$$

- $Y$: gray image, rounded to integers; $I_R, I_G, I_B$: color channels (weights of ITU-R BT.601)

### 2.2 Gaussian smoothing

$$
\tilde{g}(x,y) = \sum_{u,v} G_\sigma(u,v)\, g(x-u,\, y-v),
\qquad
G_\sigma(u,v) = \frac{1}{Z} \exp\!\left(-\frac{u^2 + v^2}{2\sigma^2}\right)
$$

- $g$: input image ($g_H$ or $Y$); $\tilde{g}$: smoothed image
- $G_\sigma$: Gaussian kernel with standard deviation $\sigma = 1$ pixel; $(u,v)$: offset inside the kernel
- $Z$: constant that makes the kernel sum to 1

### 2.3 Tissue mask

$$
T = \{(x,y) \in \Omega : \tilde{Y}(x,y) < \rho \, P_{99}(\tilde{Y})\}
$$

- $T$: set of tissue pixels
- $\tilde{Y}$: smoothed luminance; $P_{99}(\tilde{Y})$: its 99th percentile, used as white level of the image
- $\rho = 0.85$: background ratio

### 2.4 Otsu threshold

$$
p(k) = \frac{\left|\{(x,y) \in S : \tilde{g}_H(x,y) = k\}\right|}{|S|}, \qquad k = 0, \dots, 255
$$

$$
\omega_0(t) = \sum_{k=0}^{t} p(k), \qquad \omega_1(t) = 1 - \omega_0(t)
$$

$$
\mu_0(t) = \frac{1}{\omega_0(t)} \sum_{k=0}^{t} k\, p(k), \qquad
\mu_1(t) = \frac{1}{\omega_1(t)} \sum_{k=t+1}^{255} k\, p(k)
$$

$$
\sigma_B^2(t) = \omega_0(t)\, \omega_1(t)\, \bigl(\mu_0(t) - \mu_1(t)\bigr)^2,
\qquad
t^* = \arg\max_t\, \sigma_B^2(t)
$$

- $S$: pixels used for the histogram. $S = T$ in this project; $S = \Omega$ is the comparison "Otsu on the whole image".
- $p(k)$: share of pixels with gray level $k$; $|\cdot|$: number of elements
- $\omega_0, \omega_1$: probabilities of the two classes $k \le t$ and $k > t$; $\mu_0, \mu_1$: their mean gray levels
- $\sigma_B^2(t)$: between-class variance; $t^*$: selected threshold

### 2.5 Initial nuclei mask

$$
B_0 = \{(x,y) \in \Omega : \tilde{g}_H(x,y) > t^*\}
$$

- $B_0$: set of pixels classified as nuclei before cleaning

## 3. Morphology and connected components (Figure 4)

Code: `cleaning_steps` and `segment_nuclei` in `src/segmentation.py`.

### 3.1 Opening

$$
B_1 = B_0 \circ D_r = (B_0 \ominus D_r) \oplus D_r,
\qquad D_r = \{(u,v) \in \mathbb{Z}^2 : u^2 + v^2 \le r^2\}
$$

$$
B \ominus D_r = \{z : (D_r)_z \subseteq B\}, \qquad
B \oplus D_r = \{z : (D_r)_z \cap B \neq \emptyset\}
$$

- $\circ$: opening; $\ominus$: erosion; $\oplus$: dilation
- $D_r$: disk with radius $r$, the structuring element; $(D_r)_z$: disk moved to pixel $z$
- $r = 1, 1, 2, 4$ pixels for 40x, 100x, 200x, 400x

### 3.2 Filling of small holes (area closing)

$$
B_2 = B_1 \cup \bigcup_{\substack{K \in \mathcal{C}_4(B_1^c) \\ |K| < a}} K
$$

- $B_1^c$: complement of $B_1$, i.e. the background of the mask
- $\mathcal{C}_4(\cdot)$: set of connected components with 4-neighborhood
- $|K|$: area of component $K$ in pixels
- $a = 15, 40, 120, 400$ pixels for 40x, 100x, 200x, 400x

This is not the classical closing $(B \oplus D_r) \ominus D_r$: holes are selected by area, so neighboring
nuclei are not connected by this step.

### 3.3 Removal of small objects

$$
B_3 = \bigcup_{\substack{K \in \mathcal{C}_4(B_2) \\ |K| \ge a}} K
$$

- $B_3$: final nuclei mask; $a$: same minimum area as in 3.2

### 3.4 Connected components

$$
\mathcal{C}_8(B_3) = \{K_1, \dots, K_n\}, \qquad
L(x,y) = \begin{cases} i & \text{if } (x,y) \in K_i \\ 0 & \text{if } (x,y) \notin B_3 \end{cases}
$$

- $\mathcal{C}_8(\cdot)$: connected components with 8-neighborhood (including diagonals)
- $K_i$: object number $i$; $n$: number of objects; $L$: label image

## 4. Features (Figures 1 and 5)

Code: `src/features.py`. All features use only the tissue pixels $T$. Sources: Haralick et al. (1973) for the
GLCM, Ojala et al. (2002) for LBP.

### 4.1 Color features (9)

$$
m_c = \frac{1}{|T|} \sum_{(x,y) \in T} g_c(x,y), \qquad
s_c = \sqrt{\frac{1}{|T|} \sum_{(x,y) \in T} \bigl(g_c(x,y) - m_c\bigr)^2}, \qquad
\gamma_c = \frac{1}{|T|\, s_c^3} \sum_{(x,y) \in T} \bigl(g_c(x,y) - m_c\bigr)^3
$$

- $g_c$: channel $c \in \{H, E, res\}$ from 1.4
- $m_c$: mean; $s_c$: standard deviation; $\gamma_c$: skewness

### 4.2 Quantization for the GLCM

$$
q(x,y) = \min\!\left(\max\!\left(\left\lfloor N_g\, \frac{g_H(x,y) - b_{low}}{b_{high} - b_{low}} \right\rfloor,\, 0\right),\, N_g - 1\right)
$$

- $q$: quantized image; $N_g = 32$: number of gray levels; $\lfloor \cdot \rfloor$: rounding down
- $b_{low} = 1$, $b_{high} = 177$: fixed range for the configuration `deconv`

### 4.3 Gray level co-occurrence matrix

$$
N_{d,\theta}(i,j) = \left|\left\{(z, z') \in T \times T : z' = z \pm \boldsymbol{\delta}_{d,\theta},\; q(z) = i,\; q(z') = j\right\}\right|
$$

$$
P_{d,\theta}(i,j) = \frac{N_{d,\theta}(i,j)}{\sum_{i'=0}^{N_g-1} \sum_{j'=0}^{N_g-1} N_{d,\theta}(i',j')}
$$

- $N_{d,\theta}(i,j)$: number of pixel pairs with gray levels $i$ and $j$; $\pm$ makes the matrix symmetric
- $z, z'$: two pixels that both belong to the tissue; $\boldsymbol{\delta}_{d,\theta}$: offset with distance $d$ and angle $\theta$, rounded to whole pixels
- $d \in \{1, 3, 5\}$ pixels; $\theta \in \{0°, 45°, 90°, 135°\}$
- $P_{d,\theta}$: normalized matrix (sum 1). Figure 5 shows the mean of $P_{1,\theta}$ over the four angles.

### 4.4 GLCM features (12)

$$
\text{contrast} = \sum_{i,j} P(i,j)\,(i-j)^2, \qquad
\text{homogeneity} = \sum_{i,j} \frac{P(i,j)}{1 + (i-j)^2}
$$

$$
\text{energy} = \sqrt{\sum_{i,j} P(i,j)^2}, \qquad
\text{correlation} = \sum_{i,j} P(i,j)\, \frac{(i - \mu_i)(j - \mu_j)}{\sigma_i\, \sigma_j}
$$

- $P = P_{d,\theta}$; sums run over $i, j = 0, \dots, N_g - 1$
- $\mu_i, \mu_j$ and $\sigma_i, \sigma_j$: mean and standard deviation of the row and column levels under $P$
- Each feature is computed for every $\theta$ and averaged over the four angles: 4 features × 3 distances = 12

### 4.5 Local binary patterns (10)

$$
b_p = \begin{cases} 1 & \text{if } v_p \ge v_c \\ 0 & \text{if } v_p < v_c \end{cases},
\qquad
U = \sum_{p=0}^{P-1} \left| b_p - b_{(p+1) \bmod P} \right|
$$

$$
LBP^{riu2}_{P,R} = \begin{cases} \sum_{p=0}^{P-1} b_p & \text{if } U \le 2 \\ P + 1 & \text{otherwise} \end{cases}
$$

$$
h(k) = \frac{\left|\{(x,y) \in T : LBP^{riu2}_{P,R}(x,y) = k\}\right|}{|T|}, \qquad k = 0, \dots, P+1
$$

- $v_c$: value of $g_H$ at the center pixel; $v_p$: value at neighbor $p$ on a circle (interpolated between pixels)
- $P = 8$: number of neighbors (not the GLCM matrix); $R = 1$: radius in pixels
- $b_p$: bit of neighbor $p$; $U$: number of 0/1 changes around the circle
- $riu2$: rotation invariant and uniform (at most 2 changes); code 9 collects all other patterns
- $h(k)$: histogram, the 10 LBP features

### 4.6 Nuclei features (8)

$$
\text{density} = \frac{10^4\, n}{|T|}, \qquad
\text{area ratio} = \frac{1}{|T|} \sum_{i=1}^{n} A_i
$$

$$
\bar{A} = \frac{1}{n} \sum_{i=1}^{n} A_i, \qquad
A_{med} = \operatorname{median}(A_1, \dots, A_n), \qquad
s_A = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (A_i - \bar{A})^2}
$$

$$
\text{eccentricity} = \frac{1}{n} \sum_{i=1}^{n} \sqrt{1 - \frac{\lambda_{i,2}}{\lambda_{i,1}}}, \qquad
\text{solidity} = \frac{1}{n} \sum_{i=1}^{n} \frac{A_i}{A_i^{hull}}, \qquad
\text{intensity} = \frac{\sum_{i=1}^{n} \sum_{(x,y) \in K_i} g_H(x,y)}{\sum_{i=1}^{n} A_i}
$$

- $K_i$: object $i$ from 3.4, restricted to the tissue $T$; $A_i = |K_i|$: its area in pixels; $n$: number of objects
- $\lambda_{i,1} \ge \lambda_{i,2}$: eigenvalues of the covariance matrix of the pixel coordinates of object $i$
- $A_i^{hull}$: area of the convex hull of object $i$

## 5. Classification (Figure 1)

Code: `src/classify.py`.

### 5.1 Standardization

$$
z_f = \frac{x_f - \bar{x}_f}{s_f}
$$

- $x_f$: value of feature $f = 1, \dots, 39$; $\bar{x}_f, s_f$: mean and standard deviation in the training data only

### 5.2 Random Forest probability

$$
\hat{P}(\text{malignant} \mid \mathbf{z}) = \frac{1}{B} \sum_{b=1}^{B}
\frac{\sum_{i \in \ell_b(\mathbf{z})} w_{y_i}\, \mathbb{1}[y_i = 1]}{\sum_{i \in \ell_b(\mathbf{z})} w_{y_i}},
\qquad w_c = \frac{n_{train}}{2\, n_c}
$$

$$
\hat{y} = \begin{cases} \text{malignant} & \text{if } \hat{P} > 0.5 \\ \text{benign} & \text{otherwise} \end{cases}
$$

- $B = 300$: number of trees; $\mathbf{z}$: vector of the 39 standardized features
- $\ell_b(\mathbf{z})$: bootstrap training samples in the leaf of tree $b$ that $\mathbf{z}$ reaches
- $y_i \in \{0, 1\}$: class of training sample $i$ (1 = malignant); $\mathbb{1}[\cdot]$: 1 if the condition is true, else 0
- $w_c$: weight of class $c$; $n_{train}$: number of training images; $n_c$: number of them in class $c$

## 6. Reinhard normalization (Figure 6)

Code: `src/preprocessing.py`. Source: Reinhard et al. (2001). Used in the configurations `reinhard` and
`reinhard_deconv`, not in the final model.

### 6.1 RGB to $l\alpha\beta$

$$
\begin{bmatrix} L \\ M \\ S \end{bmatrix} =
\underbrace{\begin{bmatrix}
0.3811 & 0.5783 & 0.0402 \\
0.1967 & 0.7244 & 0.0782 \\
0.0241 & 0.1288 & 0.8444
\end{bmatrix}}_{A}
\begin{bmatrix} \max(I_R, 1) \\ \max(I_G, 1) \\ \max(I_B, 1) \end{bmatrix}
$$

$$
\begin{bmatrix} l \\ \alpha \\ \beta \end{bmatrix} =
\underbrace{\begin{bmatrix}
\frac{1}{\sqrt{3}} & 0 & 0 \\
0 & \frac{1}{\sqrt{6}} & 0 \\
0 & 0 & \frac{1}{\sqrt{2}}
\end{bmatrix}
\begin{bmatrix}
1 & 1 & 1 \\
1 & 1 & -2 \\
1 & -1 & 0
\end{bmatrix}}_{Q}
\begin{bmatrix} \ln L \\ \ln M \\ \ln S \end{bmatrix}
$$

- $L, M, S$: responses of the long, medium and short wave cones of the eye ($M$ is not the stain matrix here)
- $l$: brightness; $\alpha$: yellow–blue; $\beta$: red–green. This is not CIELAB.
- $A$: RGB to LMS matrix; $Q$: log LMS to $l\alpha\beta$ matrix; $\max(\cdot, 1)$ avoids $\ln(0)$

### 6.2 Matching of mean and standard deviation

$$
k'(x,y) = \frac{\sigma_k^{target}}{\sigma_k} \bigl(k(x,y) - \mu_k\bigr) + \mu_k^{target},
\qquad k \in \{l, \alpha, \beta\}
$$

- $\mu_k, \sigma_k$: mean and standard deviation of channel $k$ over all pixels of the image
- $\mu^{target} = (8.968244, -0.067573, 0.024186)$ and $\sigma^{target} = (0.284798, 0.053949, 0.012764)$: medians over the 7909 images of the dataset
- $k'$: normalized channel

### 6.3 Back to RGB

$$
\begin{bmatrix} I'_R \\ I'_G \\ I'_B \end{bmatrix} =
A^{-1} \exp\!\left( Q^{-1} \begin{bmatrix} l' \\ \alpha' \\ \beta' \end{bmatrix} \right)
$$

- $\exp$: applied to each element; the result is rounded and limited to 0–255
- $A^{-1}, Q^{-1}$: inverses of the matrices in 6.1

## References

- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. *IEEE Trans. Systems, Man, and Cybernetics*, SMC-3(6), 610–621.
- Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 24(7), 971–987.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. Systems, Man, and Cybernetics*, 9(1), 62–66.
- Reinhard, E., Adhikhmin, M., Gooch, B., & Shirley, P. (2001). Color transfer between images. *IEEE Computer Graphics and Applications*, 21(4), 34–41.
- Ruifrok, A. C., & Johnston, D. A. (2001). Quantification of histochemical staining by color deconvolution. *Anal. Quant. Cytol. Histol.*, 23(4), 291–299.
