;; Tests for the layer specs of nanograd-components: RMSNorm, LayerNorm,
;; embedding, mixer MLP, SwiGLU, token and channel mixing, the mixer
;; block, attention and the transformer block.
;;
;; Finite-difference checks use the scalar loss L = sum(W * y) for a
;; fixed random tensor W of the output's shape, as in test-gradcheck.

(import scheme
        (chicken base)
        (chicken condition)
        (chicken file)
        (chicken format)
        (srfi 1)
        (srfi 4)
        test
        yasos
        nanograd-autograd
        nanograd-spec
        nanograd-layer
        nanograd-blocks
        nanograd-mlp-mixer
        nanograd-transformer)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define rng (make-rng 2025))

(define (assert-shape expected-shape tensor name)
  (test-assert name (equal? expected-shape (tensor-shape tensor))))

(define (data->list t)
  (case (tensor-dtype t)
    ((f32) (f32vector->list (tensor-data t)))
    ((f64) (f64vector->list (tensor-data t)))))

(define (same-data? a b)
  (equal? (data->list a) (data->list b)))

(define (max-abs-diff a b)
  (fold max 0.0 (map (lambda (x y) (abs (- x y))) (data->list a) (data->list b))))

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

;; A tensor sharing the data of T, cut from the gradient graph.
(define (detach t)
  (make-base-tensor (tensor-data t) (tensor-shape t) (tensor-dtype t) #f))

(define (make-input shape #!key (dtype 'f32) (requires-grad? #t))
  (make-sampled-tensor shape dtype (lambda () (- (* 2.0 (rng-uniform rng)) 1.0))
                       requires-grad?: requires-grad?))

(define (apply-output spec vars x . options)
  (let-values (((y state) (apply layer-apply spec vars x options)))
    y))

(define (param-paths vars)
  (map (lambda (p) (path->string (car p))) (tree-paths (vars-params vars))))

(define (param-count vars)
  (apply + (map (lambda (t) (apply * (tensor-shape t))) (tree-leaves (vars-params vars)))))

(define (nonzero-grad? t)
  (let ((g (tensor-grad t)))
    (and g (any (lambda (x) (not (zero? x)))
                (case (tensor-dtype t)
                  ((f32) (f32vector->list g))
                  ((f64) (f64vector->list g)))))))

;; Gradient flows from the sum of SPEC's output to every params leaf.
(define (all-leaves-get-gradient? spec vars x)
  (for-each zero-grad! (tree-leaves (vars-params vars)))
  (backward! (sum-tensor (mul (apply-output spec vars x)
                              (make-input (tensor-shape (apply-output spec vars x))
                                          dtype: (tensor-dtype x)
                                          requires-grad?: #f))))
  (every nonzero-grad? (tree-leaves (vars-params vars))))

;; The same output on detached variables and input, without a graph.
(define (frozen-identical? spec vars x)
  (let ((y (apply-output spec vars x))
        (yf (apply-output spec (vars-map detach vars) (detach x))))
    (and (same-data? y yf)
         (not (tensor-requires-grad? yf)))))

(define (random-indices n k)
  (if (<= n k)
      (iota n)
      (let loop ((acc '()))
        (if (= (length acc) k)
            acc
            (let ((i (inexact->exact (floor (* n (rng-uniform rng))))))
              (loop (if (memv i acc) acc (cons i acc))))))))

;; Largest relative error between central differences and the analytic
;; gradient, over a few entries of every params leaf.  f64 only.  An
;; entry whose two gradients differ by less than 1e-8 in absolute value
;; counts as exact: some gradients are zero by symmetry (a bias that
;; shifts a whole row before LayerNorm), and there the relative error
;; only measures rounding noise.
(define (gradient-error spec vars x #!key (h 1e-6) (samples 4))
  (let* ((run (lambda () (apply-output spec vars x)))
         (out (run))
         (w (make-input (tensor-shape out) dtype: 'f64 requires-grad?: #f))
         (loss-value (lambda ()
                       (f64vector-ref (tensor-data (sum-tensor (mul (run) w))) 0)))
         (leaves (tree-leaves (vars-params vars))))
    (for-each zero-grad! leaves)
    (backward! (sum-tensor (mul out w)))
    (fold max 0.0
          (map (lambda (p)
                 (let ((d (tensor-data p))
                       (g (tensor-grad p)))
                   (fold max 0.0
                         (map (lambda (i)
                                (let* ((a (f64vector-ref g i))
                                       (x0 (f64vector-ref d i))
                                       (lp (begin (f64vector-set! d i (+ x0 h)) (loss-value)))
                                       (lm (begin (f64vector-set! d i (- x0 h)) (loss-value)))
                                       (num (/ (- lp lm) (* 2.0 h))))
                                  (f64vector-set! d i x0)
                                  (if (< (abs (- num a)) 1e-8)
                                      0.0
                                      (/ (abs (- num a))
                                         (max 1e-6 (+ (abs num) (abs a)))))))
                              (random-indices (f64vector-length d) samples)))))
               leaves))))

(define gradcheck-tol 1e-5)

;;; ==================================================================
;;; Normalization
;;; ==================================================================

(test-group "RMSNorm Spec"
  (let* ((spec (make-rmsnorm-spec 4 eps: 1e-5 dtype: 'f64 name: 'norm))
         (vars (layer-init spec))
         (x (make-input '(3 4) dtype: 'f64)))
    (test "learnable weight" '("weight") (param-paths vars))
    (test "weight initialized to ones" '(1.0 1.0 1.0 1.0)
          (data->list (tree-ref (vars-params vars) '(weight))))
    (test-assert "bound forward = apply"
                 (same-data? (apply-output spec vars x) (forward (bind spec vars) x))))

  (let* ((spec (make-rmsnorm-spec 4 learnable-weight: #f eps: 1e-5 dtype: 'f64))
         (vars (layer-init spec))
         (x (make-input '(2 4) dtype: 'f64))
         (y (apply-output spec vars x))
         (xs (data->list x)))
    (test "learnable-weight #f: no parameters" '() (vars-params vars))
    (test-assert "parameter-free RMSNorm: x / sqrt(mean(x^2) + eps)"
                 (< (fold max 0.0
                          (map (lambda (r)
                                 (let* ((row (take (drop xs (* r 4)) 4))
                                        (rms (sqrt (+ (/ (apply + (map * row row)) 4.0) 1e-5))))
                                   (fold max 0.0
                                         (map (lambda (xi yi) (abs (- (/ xi rms) yi)))
                                              row (take (drop (data->list y) (* r 4)) 4)))))
                               '(0 1)))
                    1e-12))
    (test-assert "gradient reaches the input"
                 (begin (backward! (sum-tensor y)) (tensor-grad x)))))

(test-group "LayerNorm Spec"
  (let* ((spec (make-layer-norm-spec '(6)))
         (vars (layer-init spec)))
    (test "gamma and beta" '("gamma" "beta") (param-paths vars))
    (test-assert "gradient to gamma and beta"
                 (all-leaves-get-gradient? spec vars (make-input '(3 6))))))

;;; ==================================================================
;;; Embedding
;;; ==================================================================

(test-group "Embedding Spec"
  (let* ((spec (make-embedding-spec 10 4 name: 'embed))
         (vars (layer-init spec rng: (make-rng 1)))
         (table (tree-ref (vars-params vars) '(table))))
    (test "table path" '("table") (param-paths vars))
    (assert-shape '(10 4) table "table shape (vocab, dim)")
    (let ((y (apply-output spec vars '(3 0 3))))
      (assert-shape '(3 4) y "one row per token")
      (test "rows are table rows" (take (drop (data->list table) 12) 4)
            (take (data->list y) 4))
      (test "token ids from a tensor"
            (data->list y)
            (data->list (apply-output spec vars (make-tensor32 (f32vector 3 0 3) '(3)
                                                               requires-grad?: #f)))))
    (test-assert "gradient reaches the table"
                 (begin (backward! (sum-tensor (apply-output spec vars '(1 2))))
                        (nonzero-grad? table))))

  (let* ((spec (make-embedding-spec 8 16 init: 'lecun-normal scale: 4.0 dtype: 'f64))
         (vars (layer-init spec rng: (make-rng 2)))
         (table (tree-ref (vars-params vars) '(table)))
         (y (apply-output spec vars '(5))))
    (test-assert "lecun-normal table within two deviations of 1/sqrt(dim)"
                 (every (lambda (v) (<= (abs v) (/ 2.0 4.0))) (data->list table)))
    (test-assert "scale multiplies the rows"
                 (< (fold max 0.0 (map (lambda (a b) (abs (- (* 4.0 a) b)))
                                       (take (drop (data->list table) 80) 16)
                                       (data->list y)))
                    1e-12))))

;;; ==================================================================
;;; Feed-forward blocks
;;; ==================================================================

(test-group "SwiGLU Hidden Size"
  (test "reference rule, D=512" 1536 (swiglu-hidden-dim 512 4 multiple-of: 256))
  (test "reference rule, L=36" 256 (swiglu-hidden-dim 36 4 multiple-of: 256))
  (test "no rounding" 96 (swiglu-hidden-dim 36 4)))

(test-group "Mixer MLP Spec"
  (let* ((spec (make-mixer-mlp-spec 6 12 activation: 'silu))
         (vars (layer-init spec rng: (make-rng 3)))
         (x (make-input '(5 6))))
    (test "variable paths" '("fc1/weight" "fc1/bias" "fc2/weight" "fc2/bias")
          (param-paths vars))
    (assert-shape '(12 6) (tree-ref (vars-params vars) '(fc1 weight)) "fc1 weight (hidden, in)")
    (assert-shape '(5 6) (apply-output spec vars x) "output shape")
    (test-assert "y = fc2(silu(fc1 x))"
                 (same-data? (apply-output spec vars x)
                             (dense-forward (tree-ref (vars-params vars) '(fc2 weight))
                                            (tree-ref (vars-params vars) '(fc2 bias))
                                            (make-identity)
                                            (silu (dense-forward
                                                   (tree-ref (vars-params vars) '(fc1 weight))
                                                   (tree-ref (vars-params vars) '(fc1 bias))
                                                   (make-identity) x)))))
    (test-assert "gradient to every leaf" (all-leaves-get-gradient? spec vars x))
    (test-assert "frozen variables give identical outputs" (frozen-identical? spec vars x)))

  (let ((vars (layer-init (make-mixer-mlp-spec 6 12 use-bias: #f))))
    (test "use-bias #f: weights only" '("fc1/weight" "fc2/weight") (param-paths vars))))

(test-group "SwiGLU Spec"
  (let* ((spec (make-swiglu-spec 6 hidden-dim: 10 use-bias: #f dtype: 'f64))
         (vars (layer-init spec rng: (make-rng 4)))
         (p (vars-params vars))
         (x (make-input '(4 6) dtype: 'f64)))
    (test "variable paths" '("w1/weight" "w2/weight" "w3/weight") (param-paths vars))
    (assert-shape '(10 6) (tree-ref p '(w1 weight)) "w1 (hidden, dim)")
    (assert-shape '(6 10) (tree-ref p '(w2 weight)) "w2 (dim, hidden)")
    (test-assert "y = w2(silu(w1 x) * w3 x)"
                 (same-data? (apply-output spec vars x)
                             (matmul-op (mul (silu (matmul-op x (transpose-tensor
                                                                 (tree-ref p '(w1 weight)) '(1 0))))
                                             (matmul-op x (transpose-tensor
                                                           (tree-ref p '(w3 weight)) '(1 0))))
                                        (transpose-tensor (tree-ref p '(w2 weight)) '(1 0)))))
    (test-assert "finite differences (f64, no bias)"
                 (< (gradient-error spec vars x) gradcheck-tol)))

  (let* ((spec (make-swiglu-spec 6 expansion-factor: 2 dtype: 'f64))
         (vars (layer-init spec rng: (make-rng 5)))
         (x (make-input '(3 6) dtype: 'f64)))
    (test "default use-bias keeps biases" 6 (length (tree-leaves (vars-params vars))))
    (test "hidden = expansion * dim" '(12 6)
          (tensor-shape (tree-ref (vars-params vars) '(w1 weight))))
    (test-assert "finite differences (f64, with bias)"
                 (< (gradient-error spec vars x) gradcheck-tol))
    (test-assert "frozen variables give identical outputs" (frozen-identical? spec vars x))))

;;; ==================================================================
;;; Token and channel mixing
;;; ==================================================================

(test-group "Token Mixing Spec"
  (let* ((spec (make-token-mixing-spec 5 expansion-factor: 2))
         (vars (layer-init spec rng: (make-rng 6)))
         (x (make-input '(5 3))))
    (test "variable paths (gelu-mlp)" '("fc1/weight" "fc1/bias" "fc2/weight" "fc2/bias")
          (param-paths vars))
    (assert-shape '(10 5) (tree-ref (vars-params vars) '(fc1 weight)) "fc1 weight (Ht, T)")
    (assert-shape '(5 3) (apply-output spec vars x) "output shape (T, D)")
    (test-assert "y = transpose(mlp(transpose(x)))"
                 (same-data? (apply-output spec vars x)
                             (transpose-tensor
                              (apply-output (make-mixer-mlp-spec 5 10) vars
                                            (transpose-tensor x '(1 0)))
                              '(1 0)))))

  (let* ((spec (make-token-mixing-spec 5 kind: 'swiglu hidden-dim: 8 use-bias: #f))
         (vars (layer-init spec)))
    (test "variable paths (swiglu)" '("w1/weight" "w2/weight" "w3/weight") (param-paths vars))
    (assert-shape '(8 5) (tree-ref (vars-params vars) '(w1 weight)) "w1 weight (H, T)")))

(test-group "Channel Mixing Spec"
  (let ((vars (layer-init (make-channel-mixing-spec 6 kind: 'swiglu mlp-hidden-dim: 9))))
    (test "swiglu channel mixing" 6 (length (tree-leaves (vars-params vars))))
    (assert-shape '(9 6) (tree-ref (vars-params vars) '(w1 weight)) "w1 weight (H, D)"))
  (let ((vars (layer-init (make-channel-mixing-spec 6 expansion-factor: 2))))
    (assert-shape '(12 6) (tree-ref (vars-params vars) '(fc1 weight)) "fc1 weight (eD, D)")))

;;; ==================================================================
;;; Mixer block
;;; ==================================================================

;; The block formula written out with separately built child specs.
(define (hand-mixer-block x vars position T D eps #!key (token-mlp 'gelu-mlp)
                          (channel-mlp 'gelu-mlp) (use-bias #t) (dtype 'f64))
  (let* ((tm (make-token-mixing-spec T kind: token-mlp use-bias: use-bias dtype: dtype))
         (cm (make-channel-mixing-spec D kind: channel-mlp use-bias: use-bias dtype: dtype))
         (p (vars-params vars))
         (tmix (lambda (z) (apply-output tm (child-vars vars 'token-mix) z)))
         (cmix (lambda (z) (apply-output cm (child-vars vars 'channel-mix) z)))
         (n1 (lambda (z) (rmsnorm z (tree-ref p '(norm1 weight)) epsilon: eps)))
         (n2 (lambda (z) (rmsnorm z (tree-ref p '(norm2 weight)) epsilon: eps))))
    (case position
      ((pre) (let ((h (add x (tmix (n1 x)))))
               (add h (cmix (n2 h)))))
      ((post) (let ((h (n1 (add x (tmix x)))))
                (n2 (add h (cmix h))))))))

(test-group "Mixer Block Spec Variables"
  (let* ((spec (make-mixer-block-spec 4 6 name: 'block0))
         (vars (layer-init spec rng: (make-rng 7))))
    (test "variable paths in parameter order"
          '("token-mix/fc1/weight" "token-mix/fc1/bias" "token-mix/fc2/weight" "token-mix/fc2/bias"
            "channel-mix/fc1/weight" "channel-mix/fc1/bias"
            "channel-mix/fc2/weight" "channel-mix/fc2/bias"
            "norm1/weight" "norm2/weight")
          (param-paths vars))
    (test "no state" '() (vars-state vars))
    (test "same parameter count as make-mlp-mixer-block"
          (apply + (map (lambda (t) (apply * (tensor-shape t)))
                        (parameters (make-mlp-mixer-block 4 6))))
          (param-count vars)))

  (let* ((spec (make-mixer-block-spec 4 6 token-mlp: 'swiglu channel-mlp: 'swiglu
                                      use-bias: #f learnable-norm: #f norm-position: 'post))
         (vars (layer-init spec)))
    (test "TRM configuration: swiglu, no bias, no norm weights"
          '("token-mix/w1/weight" "token-mix/w2/weight" "token-mix/w3/weight"
            "channel-mix/w1/weight" "channel-mix/w2/weight" "channel-mix/w3/weight")
          (param-paths vars)))

  (let ((vars (layer-init (make-mixer-block-spec 4 6 norm: 'layernorm))))
    (test "layernorm: gamma and beta"
          '("norm1/gamma" "norm1/beta" "norm2/gamma" "norm2/beta")
          (take-right (param-paths vars) 4)))

  (test-assert "unknown norm-position is an error"
               (raises? (lambda () (make-mixer-block-spec 4 6 norm-position: 'middle)))))

(test-group "Mixer Block Norm Position"
  (let* ((T 4) (D 6) (eps 1e-5)
         (pre (make-mixer-block-spec T D eps: eps dtype: 'f64 norm-position: 'pre))
         (post (make-mixer-block-spec T D eps: eps dtype: 'f64 norm-position: 'post))
         (vars (layer-init pre rng: (make-rng 8)))
         (x (make-input (list T D) dtype: 'f64))
         (y-pre (apply-output pre vars x))
         (y-post (apply-output post vars x)))
    (assert-shape (list T D) y-pre "pre-norm output shape")
    (test-assert "pre-norm and post-norm differ" (> (max-abs-diff y-pre y-post) 1e-6))
    (test-assert "pre-norm matches h = x + T(N1 x), y = h + C(N2 h)"
                 (same-data? y-pre (hand-mixer-block x vars 'pre T D eps)))
    (test-assert "post-norm matches h = N1(x + T x), y = N2(h + C h)"
                 (same-data? y-post (hand-mixer-block x vars 'post T D eps)))))

(test-group "Mixer Block Forward, Gradients and Frozen Variables"
  (let* ((spec (make-mixer-block-spec 4 6 token-mlp: 'swiglu channel-mlp: 'swiglu))
         (vars (layer-init spec rng: (make-rng 9)))
         (layer (bind spec vars))
         (x (make-input '(4 6))))
    (test-assert "bound forward = apply, bit for bit"
                 (same-data? (apply-output spec vars x) (forward layer x)))
    (test-assert "apply returns the given state (eq?)"
                 (let-values (((y s) (layer-apply spec vars x))) (eq? s (vars-state vars))))
    (test-assert "gradient to every leaf" (all-leaves-get-gradient? spec vars x))
    (test-assert "frozen variables give identical outputs" (frozen-identical? spec vars x))
    (test-assert "frozen apply builds no graph"
                 (not (tensor-backward-fn (apply-output spec (vars-map detach vars) (detach x)))))))

(test-group "Mixer Block Finite Differences (f64)"
  (for-each
   (lambda (cfg)
     (let* ((spec (apply make-mixer-block-spec 4 6 dtype: 'f64 eps: 1e-5 (cdr cfg)))
            (vars (layer-init spec rng: (make-rng 10)))
            (x (make-input '(4 6) dtype: 'f64))
            (err (gradient-error spec vars x)))
       (printf "  ~A: max relative error ~A~%" (car cfg) err)
       (test-assert (string-append (car cfg) ": analytic gradient matches")
                    (< err gradcheck-tol))))
   '(("pre-norm, gelu" norm-position: pre)
     ("post-norm, swiglu, no bias, no norm weight"
      norm-position: post token-mlp: swiglu channel-mlp: swiglu
      use-bias: #f learnable-norm: #f)
     ("post-norm, gelu, layernorm" norm-position: post norm: layernorm))))

;;; ==================================================================
;;; Attention and transformer block
;;; ==================================================================

(test-group "Attention Spec"
  (let* ((rope (make-rope-embedding 8 2 dtype: 'f64))
         (spec (make-attention-spec 4 2 rope: rope causal?: #t dtype: 'f64))
         (vars (layer-init spec rng: (make-rng 11)))
         (x (make-input '(3 4) dtype: 'f64)))
    (test "variable paths"
          '("wq/weight" "wq/bias" "wk/weight" "wk/bias" "wv/weight" "wv/bias" "wo/weight" "wo/bias")
          (param-paths vars))
    (assert-shape '(3 4) (apply-output spec vars x) "output shape")
    (test-assert "RoPE changes the output"
                 (> (max-abs-diff (apply-output spec vars x)
                                  (apply-output (make-attention-spec 4 2 causal?: #t dtype: 'f64)
                                                vars x))
                    1e-9))
    (test-assert "without a cache, scores depend on relative positions only"
                 (< (max-abs-diff (apply-output spec vars x)
                                  (apply-output spec vars x position: 2))
                    1e-12))
    (test-assert "bound forward with position = apply"
                 (same-data? (apply-output spec vars x position: 1)
                             (forward (bind spec vars) x position: 1)))
    (test-assert "frozen variables give identical outputs" (frozen-identical? spec vars x))
    (test-assert "finite differences (f64)" (< (gradient-error spec vars x) gradcheck-tol)))

  (let ((vars (layer-init (make-attention-spec 4 2 use-bias: #f))))
    (test "use-bias #f: four weights" 4 (length (tree-leaves (vars-params vars))))))

(test-group "Transformer Block Spec"
  (let* ((rope (make-rope-embedding 8 2 dtype: 'f64))
         (pre (make-transformer-block-spec 4 2 8 rope: rope dtype: 'f64))
         (post (make-transformer-block-spec 4 2 8 rope: rope dtype: 'f64 norm-position: 'post))
         (vars (layer-init pre rng: (make-rng 12)))
         (x (make-input '(3 4) dtype: 'f64)))
    (test "norm weights first, then attention and ffn"
          '("norm1/weight" "norm2/weight" "attn/wq/weight")
          (take (param-paths vars) 3))
    (test "same parameter count as make-transformer-block"
          (apply + (map (lambda (t) (apply * (tensor-shape t)))
                        (parameters (make-transformer-block 4 2 8))))
          (param-count vars))
    (test-assert "pre-norm and post-norm differ"
                 (> (max-abs-diff (apply-output pre vars x) (apply-output post vars x)) 1e-6))
    (test-assert "finite differences, pre-norm (f64)"
                 (< (gradient-error pre vars x) gradcheck-tol))
    (test-assert "finite differences, post-norm (f64)"
                 (< (gradient-error post vars x) gradcheck-tol))))

;;; ==================================================================
;;; Batch inputs
;;; ==================================================================

;; SPEC applied to a batch stacked from EXAMPLES equals SPEC applied to
;; each example, and its parameter gradients are the sums of the
;; per-example gradients.  Returns the largest difference found.
(define (batch-difference spec vars examples)
  (let* ((leaves (tree-leaves (vars-params vars)))
         (grads (lambda ()
                  (append-map (lambda (p) (f64vector->list (tensor-grad p))) leaves)))
         (batch (stack-examples (map detach examples)))
         (y (apply-output spec vars batch)))
    (for-each zero-grad! leaves)
    (backward! (sum-tensor (mul y y)))
    (let ((batch-grads (grads)))
      (for-each zero-grad! leaves)
      (let ((ys (map (lambda (x)
                       (let ((yx (apply-output spec vars (detach x))))
                         (backward! (sum-tensor (mul yx yx)))
                         yx))
                     examples)))
        (max (fold max 0.0 (map (lambda (a b) (abs (- a b)))
                                (data->list y) (append-map data->list ys)))
             (fold max 0.0 (map (lambda (a b) (abs (- a b)))
                                batch-grads (grads))))))))

(test-group "Batch Inputs"
  (let* ((spec (make-embedding-spec 7 3 dtype: 'f64 scale: 2.0))
         (vars (layer-init spec rng: (make-rng 20)))
         (rows (lambda (ids) (apply-output spec vars ids))))
    (assert-shape '(2 4 3) (rows '((1 2 3 4) (0 6 5 1))) "embedding of two token lists")
    (test "embedding of a batch = embeddings of its lists"
          (append (data->list (rows '(1 2 3 4))) (data->list (rows '(0 6 5 1))))
          (data->list (rows '((1 2 3 4) (0 6 5 1)))))
    (assert-shape '(2 2 3)
                  (rows (make-base-tensor (f64vector 1.0 2.0 3.0 4.0) '(2 2) 'f64 #f))
                  "embedding of a (2, 2) tensor of ids")
    (test-assert "token lists of different lengths are an error"
                 (raises? (lambda () (rows '((1 2) (3)))))))

  (let* ((spec (make-token-mixing-spec 4 kind: 'swiglu hidden-dim: 8 dtype: 'f64))
         (vars (layer-init spec rng: (make-rng 21))))
    (test-assert "token mixing: batch = examples"
                 (< (batch-difference spec vars (list (make-input '(4 3) dtype: 'f64)
                                                      (make-input '(4 3) dtype: 'f64)))
                    1e-12)))

  (let* ((spec (make-mixer-block-spec 4 6 dtype: 'f64 eps: 1e-5 norm-position: 'post
                                      token-mlp: 'swiglu channel-mlp: 'swiglu
                                      use-bias: #f learnable-norm: #f init: 'lecun-normal))
         (vars (layer-init spec rng: (make-rng 22)))
         (examples (list (make-input '(4 6) dtype: 'f64) (make-input '(4 6) dtype: 'f64)
                         (make-input '(4 6) dtype: 'f64))))
    (assert-shape '(3 4 6) (apply-output spec vars (stack-examples examples))
                  "mixer block keeps the batch shape")
    (test-assert "mixer block: batch = examples"
                 (< (batch-difference spec vars examples) 1e-12))
    (test-assert "mixer block on a batch: finite differences (f64)"
                 (< (gradient-error spec vars (stack-examples examples)) gradcheck-tol)))

  (let* ((rope (make-rope-embedding 8 2 dtype: 'f64))
         (spec (make-transformer-block-spec 4 2 8 rope: rope dtype: 'f64 norm-position: 'post
                                            use-bias: #f learnable-norm: #f))
         (vars (layer-init spec rng: (make-rng 23)))
         (examples (list (make-input '(3 4) dtype: 'f64) (make-input '(3 4) dtype: 'f64))))
    (assert-shape '(2 3 4) (apply-output spec vars (stack-examples examples))
                  "transformer block keeps the batch shape")
    (test-assert "transformer block with RoPE: batch = examples"
                 (< (batch-difference spec vars examples) 1e-12))
    (test-assert "transformer block on a batch: finite differences (f64)"
                 (< (gradient-error spec vars (stack-examples examples)) gradcheck-tol))
    (let* ((causal (make-attention-spec 8 4 rope: (make-rope-embedding 8 2 dtype: 'f64)
                                        causal?: #t dtype: 'f64))
           (cvars (layer-init causal rng: (make-rng 24)))
           (three (list (make-input '(5 8) dtype: 'f64) (make-input '(5 8) dtype: 'f64)
                        (make-input '(5 8) dtype: 'f64))))
      (test-assert "causal attention with RoPE and 4 heads: batch = examples"
                   (< (batch-difference causal cvars three) 1e-12))
      (test-assert "causal attention on a batch: finite differences (f64)"
                   (< (gradient-error causal cvars (stack-examples three)) gradcheck-tol)))
    (let* ((plain (make-attention-spec 6 3 use-bias: #f dtype: 'f64))
           (pvars (layer-init plain rng: (make-rng 25)))
           (two (list (make-input '(4 6) dtype: 'f64) (make-input '(4 6) dtype: 'f64))))
      (test-assert "attention without RoPE or mask, 3 heads: batch = examples"
                   (< (batch-difference plain pvars two) 1e-12)))
    (test-assert "attention with a KV cache rejects a batch"
                 (raises? (lambda ()
                            (apply-output (make-attention-spec 4 2 dtype: 'f64)
                                          (layer-init (make-attention-spec 4 2 dtype: 'f64))
                                          (stack-examples examples)
                                          kv-cache: (make-kv-cache 1 2 8 2 dtype: 'f64)))))))

;;; ==================================================================
;;; Bound constructors
;;; ==================================================================

(test-group "Existing Constructors Are Bound Specs"
  (test-assert "make-mlp-mixer-block" (mixer-block-spec? (layer-spec (make-mlp-mixer-block 4 6))))
  (test-assert "make-rmsnorm-layer" (rmsnorm-spec? (layer-spec (make-rmsnorm-layer '(6)))))
  (test-assert "make-ffn-block keeps ffn-block?" (ffn-block? (make-ffn-block 4 8)))
  (test-assert "make-ffn-block is a SwiGLU spec" (swiglu-spec? (layer-spec (make-ffn-block 4 8))))
  (test-assert "make-multihead-attention keeps multihead-attention?"
               (multihead-attention? (make-multihead-attention 4 2)))
  (test "make-mixer-mlp keeps its name" "MixerMLP" (layer-name (make-mixer-mlp 4 8))))

;;; ==================================================================
;;; Configurations and checkpoints
;;; ==================================================================

(test-group "Configurations"
  (for-each
   (lambda (spec)
     (test (format #f "config round trip: ~A" (spec-type spec))
           (layer-config spec)
           (layer-config (config->spec (layer-config spec)))))
   (list (make-rmsnorm-spec 6 learnable-weight: #f eps: 1e-5)
         (make-layer-norm-spec 6)
         (make-embedding-spec 9 6 init: 'lecun-normal scale: 2.0)
         (make-mixer-mlp-spec 6 12 activation: 'silu)
         (make-swiglu-spec 6 hidden-dim: 10 use-bias: #f)
         (make-token-mixing-spec 4 kind: 'swiglu)
         (make-mixer-block-spec 4 6 token-mlp: 'swiglu channel-mlp: 'swiglu use-bias: #f
                                learnable-norm: #f norm-position: 'post eps: 1e-5
                                init: 'lecun-normal)
         (make-attention-spec 4 2 rope: (make-rope-embedding 8 2) causal?: #t)
         (make-transformer-block-spec 4 2 8 norm-position: 'post))))

(test-group "Mixer Block Checkpoint"
  (let* ((spec (make-sequential-spec
                (list (make-mixer-block-spec 4 6 channel-mlp: 'swiglu norm-position: 'post
                                             name: 'block0)
                      (make-mixer-block-spec 4 6 channel-mlp: 'swiglu norm-position: 'post
                                             name: 'block1))
                name: 'net))
         (vars (layer-init spec rng: (make-rng 13)))
         (x (make-input '(4 6)))
         (file "test-specs-checkpoint.cbor"))
    (test-assert "paths name both blocks"
                 (and (member "block0/norm2/weight" (param-paths vars))
                      (member "block1/channel-mix/w3/bias" (param-paths vars))))
    (save-checkpoint file spec vars)
    (let-values (((spec2 vars2 extra) (load-checkpoint file)))
      (test "config restored" (layer-config spec) (layer-config spec2))
      (test-assert "same outputs after loading"
                   (same-data? (apply-output spec vars x) (apply-output spec2 vars2 x))))
    (delete-file* file)))

(test-exit)
