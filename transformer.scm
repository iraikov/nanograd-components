;; Transformer with RoPE and KV caching for Nanograd.
;;
;; The architecture follows LLAMA2: token embeddings, a stack of
;; pre-norm blocks (RMSNorm -> multi-head self-attention -> residual,
;; RMSNorm -> SwiGLU feed-forward -> residual), a final RMSNorm, and an
;; output projection tied to the token embedding matrix.
;;
;; Every step of the forward pass is differentiable: the embedding
;; lookup, the rotary position embedding, the attention heads and the
;; output logits all propagate gradients to the parameters.  Sequences
;; are processed as (seq_len, d_model) matrices; attention heads are
;; column blocks of width head_size.
;;
;; The KV cache supports incremental generation.  Each forward call
;; with a cache appends the keys and values of its tokens after the
;; ones already cached and attends over the whole cached prefix.

(module nanograd-transformer
  (
   ;; RoPE operations
   make-rope-embedding
   rope-embedding?
   apply-rope-rotation
   rope-rotate-rows
   get-frequencies
   rope-head-size

   ;; KV Cache
   make-kv-cache
   kv-cache?
   cache-kv-pair!
   get-cached-kv
   kv-cache-length
   clear-cache!

   ;; Specs
   make-attention-spec attention-spec?
   make-transformer-block-spec transformer-block-spec?

   ;; Attention
   make-multihead-attention
   multihead-attention?
   scaled-dot-product-attention
   multihead-attention-core
   causal-mask

   ;; Differentiable helpers
   embedding-lookup
   slice-columns
   concat-columns
   stack-examples

   ;; Feed-Forward Network
   make-ffn-block
   ffn-block?

   ;; Transformer Block
   make-transformer-block
   transformer-block?

   ;; Full Transformer
   make-transformer
   transformer?
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (chicken random)
   (srfi 1)
   (srfi 4)
   yasos
   blas
   nanograd-autograd
   nanograd-spec
   nanograd-layer
   nanograd-blocks
   (only array-morphisms-core make-morphism morph-from-list)
   (only array-morphisms-basic-ops morph-exp morph-reduce morph+ morph- morph* morph/)
   (only array-morphisms-structural-ops morph-transpose)
   (only array-morphisms-blas-exec morph-matmul)
   (prefix array-morphisms-grad am:)
   (only nanograd-array-morphisms lazy-tensor-morph-variable get-or-make-lazy)
   )

  ;; Hygienic macro for dtype-based operation dispatch
  (include "with-dtype.scm")

  ;;; ==================================================================
  ;;; Small tensor helpers
  ;;; ==================================================================

  (define (make-constant-tensor data shape dtype)
    "A tensor that does not require gradients."
    (make-base-tensor data shape dtype #f))

  (define (make-ones-parameter n dtype)
    (case dtype
      ((f32) (make-tensor32 (make-f32vector n 1.0) (list n)))
      ((f64) (make-tensor64 (make-f64vector n 1.0) (list n)))))

  (define (slice-columns x start width)
    "Columns [START, START+WIDTH) of the matrix X (rows, cols).
     The gradient is scattered back into the same columns of X."
    (require-strict-tensors 'slice-columns x)
    (let* ((dtype (tensor-dtype x))
           (shape (tensor-shape x))
           (rows (car shape))
           (cols (cadr shape))
           (src (tensor-data x))
           (out (with-dtype dtype (vec (* rows width) 0.0)))
           (requires-grad? (tensor-requires-grad? x)))
      (unless (<= (+ start width) cols)
        (error 'slice-columns "column range out of bounds" start width cols))
      (do ((r 0 (+ r 1))) ((= r rows))
        (with-dtype dtype
          (copy-to out src Xoffset: (+ (* r cols) start)
                   Yoffset: (* r width) size: width)))
      (let ((result (make-base-tensor out (list rows width) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn!
           result
           (lambda ()
             (let ((g (tensor-grad result))
                   (gx (with-dtype dtype (vec (* rows cols) 0.0))))
               (do ((r 0 (+ r 1))) ((= r rows))
                 (with-dtype dtype
                   (copy-to gx g Xoffset: (* r width)
                            Yoffset: (+ (* r cols) start) size: width)))
               (add-to-grad! x gx)))
           (list x)))
        result)))

  (define (concat-columns xs)
    "Concatenate matrices with equal row counts along the column axis.
     The gradient of each input is its column block of the output gradient."
    (apply require-strict-tensors 'concat-columns xs)
    (let* ((x0 (car xs))
           (dtype (tensor-dtype x0))
           (rows (car (tensor-shape x0)))
           (widths (map (lambda (x) (cadr (tensor-shape x))) xs))
           (cols (apply + widths))
           (out (with-dtype dtype (vec (* rows cols) 0.0)))
           (requires-grad? (any tensor-requires-grad? xs)))
      (let loop ((xs xs) (widths widths) (start 0))
        (unless (null? xs)
          (let ((src (tensor-data (car xs))) (w (car widths)))
            (do ((r 0 (+ r 1))) ((= r rows))
              (with-dtype dtype
                (copy-to out src Xoffset: (* r w)
                         Yoffset: (+ (* r cols) start) size: w)))
            (loop (cdr xs) (cdr widths) (+ start w)))))
      (let ((result (make-base-tensor out (list rows cols) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn!
           result
           (lambda ()
             (let ((g (tensor-grad result)))
               (let loop ((xs xs) (widths widths) (start 0))
                 (unless (null? xs)
                   (let ((x (car xs)) (w (car widths)))
                     (when (tensor-requires-grad? x)
                       (let ((gx (with-dtype dtype (vec (* rows w) 0.0))))
                         (do ((r 0 (+ r 1))) ((= r rows))
                           (with-dtype dtype
                             (copy-to gx g Xoffset: (+ (* r cols) start)
                                      Yoffset: (* r w) size: w)))
                         (add-to-grad! x gx)))
                     (loop (cdr xs) (cdr widths) (+ start w)))))))
           xs))
        result)))

  (define (stack-examples xs)
    "Stack tensors of equal shape s along a new first axis, giving shape
     (length XS) followed by s.  The gradient of each input is its slice
     of the output gradient."
    (apply require-strict-tensors 'stack-examples xs)
    (let* ((x0 (car xs))
           (dtype (tensor-dtype x0))
           (shape (tensor-shape x0))
           (size (apply * shape))
           (count (length xs))
           (out (with-dtype dtype (vec (* count size) 0.0)))
           (requires-grad? (any tensor-requires-grad? xs)))
      (let loop ((xs xs) (i 0))
        (unless (null? xs)
          (with-dtype dtype
            (copy-to out (tensor-data (car xs)) Yoffset: (* i size) size: size))
          (loop (cdr xs) (+ i 1))))
      (let ((result (make-base-tensor out (cons count shape) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn!
           result
           (lambda ()
             (let ((g (tensor-grad result)))
               (let loop ((xs xs) (i 0))
                 (unless (null? xs)
                   (let ((x (car xs)))
                     (when (tensor-requires-grad? x)
                       (let ((gx (with-dtype dtype (vec size 0.0))))
                         (with-dtype dtype
                           (copy-to gx g Xoffset: (* i size) size: size))
                         (add-to-grad! x gx))))
                   (loop (cdr xs) (+ i 1))))))
           xs))
        result)))

  ;; embedding-lookup is defined in nanograd-blocks and re-exported
  ;; from this module.

  ;;; ==================================================================
  ;;; RoPE (Rotary Position Embedding)
  ;;; ==================================================================

  (define-predicate rope-embedding?)
  (define-operation (get-frequencies rope pos))
  (define-operation (rope-head-size rope))
  (define-operation (rope-max-seq-len rope))
  (define-operation (rope-base rope))

  (define (make-rope-embedding max-seq-len head-size #!key (base 10000.0) (dtype 'f32))
    "Create a RoPE lookup table.

     Precomputes cos(p * f_i) and sin(p * f_i) for every position p below
     MAX-SEQ-LEN and every pair index i below head_size/2, where
     f_i = BASE^(-2i / head_size)."

    (let* ((half-dim (quotient head-size 2))
           (freqs-real (with-dtype dtype (vec (* max-seq-len half-dim) 0.0)))
           (freqs-imag (with-dtype dtype (vec (* max-seq-len half-dim) 0.0))))

      (unless (even? head-size)
        (error 'make-rope-embedding "head size must be even" head-size))

      (with-dtype dtype
                  (do ((pos 0 (+ pos 1)))
                      ((= pos max-seq-len))
                    (do ((i 0 (+ i 1)))
                        ((= i half-dim))
                      (let* ((freq (/ 1.0 (expt base (/ (* 2.0 i) head-size))))
                             (angle (* pos freq))
                             (idx (+ (* pos half-dim) i)))
                        (elt-set! freqs-real idx (cos angle))
                        (elt-set! freqs-imag idx (sin angle))))))

      (object
       ((rope-embedding? self) #t)
       ((layer? self) #t)
       ((rope-head-size self) head-size)
       ((rope-max-seq-len self) max-seq-len)
       ((rope-base self) base)

       ;; Cos/sin vectors (length head_size/2) for one position
       ((get-frequencies self pos)
        (let ((start (* pos half-dim)))
          (case dtype
            ((f32) (values (ssub freqs-real start half-dim)
                           (ssub freqs-imag start half-dim)))
            ((f64) (values (dsub freqs-real start half-dim)
                           (dsub freqs-imag start half-dim)))
            (else (error 'get-frequencies "unsupported dtype" dtype)))))

       ((parameters self) '())
       ((zero-grad-layer! self) (void)))))

  (define (rope-rotate-rows x rope start-pos)
    "Rotate the rows of X (seq_len, d), or of each example of a batch X
     (b, seq_len, d), with RoPE.

     Row t of a sequence is taken to sit at position START-POS + t.  Each row is split
     into heads of width (rope-head-size ROPE); inside a head the pair
     (x_2i, x_2i+1) is rotated by the angle for pair index i.  The
     backward pass applies the inverse rotation to the gradient."
    (require-strict-tensors 'rope-rotate-rows x)
    (let* ((dtype (tensor-dtype x))
           (shape (tensor-shape x))
           (d (last shape))
           (rows (quotient (apply * shape) d))
           (seq-len (if (> (length shape) 2) (list-ref shape (- (length shape) 2)) rows))
           (hs (rope-head-size rope))
           (src (tensor-data x))
           (out (with-dtype dtype (vec (* rows d) 0.0)))
           (requires-grad? (tensor-requires-grad? x)))
      ;; ROTATE! writes R(sign * angle) v into DST for every pair.
      (define (rotate! dst v sign)
        (do ((t 0 (+ t 1))) ((= t rows))
          (let-values (((cs sn) (get-frequencies rope (+ start-pos (modulo t seq-len)))))
            (let ((off (* t d)))
              (do ((j 0 (+ j 2))) ((>= j d))
                (let* ((i (quotient (modulo j hs) 2))
                       (c (with-dtype dtype (elt-ref cs i)))
                       (s (* sign (with-dtype dtype (elt-ref sn i))))
                       (a (with-dtype dtype (elt-ref v (+ off j))))
                       (b (with-dtype dtype (elt-ref v (+ off j 1)))))
                  (with-dtype dtype
                    (elt-set! dst (+ off j) (- (* a c) (* b s)))
                    (elt-set! dst (+ off j 1) (+ (* a s) (* b c))))))))))

      (unless (zero? (modulo d hs))
        (error 'rope-rotate-rows "row width is not a multiple of the head size" d hs))
      (unless (<= (+ start-pos seq-len) (rope-max-seq-len rope))
        (error 'rope-rotate-rows "position exceeds RoPE table" (+ start-pos seq-len)))

      (rotate! out src 1.0)
      (let ((result (make-base-tensor out shape dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn!
           result
           (lambda ()
             (let ((gx (with-dtype dtype (vec (* rows d) 0.0))))
               (rotate! gx (tensor-grad result) -1.0)
               (add-to-grad! x gx)))
           (list x)))
        result)))

  (define (apply-rope-rotation Q K rope pos)
    "Apply RoPE at position POS to one query and one key.

     Q and K have shape (n_heads, head_size).
     Returns (values Q-rotated K-rotated), both differentiable."
    (let* ((shape (tensor-shape Q))
           (flat (list 1 (apply * shape)))
           (rot (lambda (t)
                  (reshape (rope-rotate-rows (reshape t flat) rope pos) shape))))
      (values (rot Q) (rot K))))

  ;;; ==================================================================
  ;;; KV Cache for Generation
  ;;; ==================================================================

  (define-predicate kv-cache?)
  (define-operation (cache-kv-pair! cache layer-idx k v pos))
  (define-operation (get-cached-kv cache layer-idx pos))
  (define-operation (kv-cache-length cache))
  (define-operation (clear-cache! cache))

  (define (make-kv-cache n-layers n-heads max-seq-len head-size #!key (dtype 'f32))
    "Create a key/value cache for incremental generation.

     For each layer the cache holds up to MAX-SEQ-LEN rows of keys and
     values, each row of width n_heads * head_size.  The cache is used
     for inference only and records no gradients."

    (let* ((row (* n-heads head-size))
           (layer-size (* max-seq-len row))
           (key-cache (with-dtype dtype (vec (* n-layers layer-size) 0.0)))
           (value-cache (with-dtype dtype (vec (* n-layers layer-size) 0.0)))
           (cached-length 0))

      (object
       ((kv-cache? self) #t)

       ;; Number of positions stored so far
       ((kv-cache-length self) cached-length)

       ;; Store the rows of K and V (shape (T, d) or (T, n_heads,
       ;; head_size)) at positions POS .. POS+T-1 of layer LAYER-IDX.
       ((cache-kv-pair! self layer-idx k v pos)
        (let* ((n (apply * (tensor-shape k)))
               (t (quotient n row))
               (offset (+ (* layer-idx layer-size) (* pos row))))
          (unless (<= (+ pos t) max-seq-len)
            (error 'cache-kv-pair! "KV cache is full" (+ pos t) max-seq-len))
          (with-dtype dtype
            (copy-to key-cache (tensor-data k) Yoffset: offset size: n)
            (copy-to value-cache (tensor-data v) Yoffset: offset size: n))
          (set! cached-length (max cached-length (+ pos t)))))

       ;; Cached keys and values for positions 0 .. POS of a layer, as
       ;; (values K V) with shape (POS+1, n_heads, head_size).
       ((get-cached-kv self layer-idx pos)
        (let* ((layer-offset (* layer-idx layer-size))
               (seq-len (+ pos 1))
               (kv-size (* seq-len row)))
          (values
           (make-constant-tensor
            (with-dtype dtype (subvec key-cache layer-offset kv-size))
            (list seq-len n-heads head-size) dtype)
           (make-constant-tensor
            (with-dtype dtype (subvec value-cache layer-offset kv-size))
            (list seq-len n-heads head-size) dtype))))

       ;; Clear cache for a new sequence
       ((clear-cache! self)
        (set! cached-length 0)
        (with-dtype dtype
          (do ((i 0 (+ i 1)))
              ((= i (vector-length-for-dtype key-cache dtype)))
            (elt-set! key-cache i 0.0)
            (elt-set! value-cache i 0.0)))))))

  ;;; ==================================================================
  ;;; Scaled dot-product attention
  ;;; ==================================================================

  (define (causal-mask q-len kv-len dtype)
    "Additive mask (Q-LEN, KV-LEN).  Query row i sits at absolute
     position (KV-LEN - Q-LEN) + i and may attend to keys at positions
     up to and including its own; later keys get -1e9."
    (let ((m (with-dtype dtype (vec (* q-len kv-len) 0.0)))
          (offset (- kv-len q-len)))
      (do ((i 0 (+ i 1))) ((= i q-len))
        (do ((j (+ i offset 1) (+ j 1))) ((>= j kv-len))
          (with-dtype dtype (elt-set! m (+ (* i kv-len) j) -1e9))))
      (make-constant-tensor m (list q-len kv-len) dtype)))

  (define (repeated-causal-mask count len dtype)
    "COUNT copies of the causal mask (LEN, LEN) of a sequence attending
     to itself, as a constant (COUNT, LEN, LEN)."
    (let* ((one (tensor-data (causal-mask len len dtype)))
           (size (* len len))
           (m (with-dtype dtype (vec (* count size) 0.0))))
      (do ((i 0 (+ i 1))) ((= i count))
        (with-dtype dtype (copy-to m one Yoffset: (* i size) size: size)))
      (make-constant-tensor m (list count len len) dtype)))

  (define (multihead-attention-core Q K V n-heads #!key (causal? #f))
    "Multi-head attention on matrices.

     Q is (q_len, d); K and V are (kv_len, d); head h uses columns
     [h*hs, (h+1)*hs) with hs = d / N-HEADS.  For each head
       O_h = softmax(Q_h K_h^T / sqrt(hs) + M) V_h
     where M is the causal mask when CAUSAL? is true.  Returns the
     heads concatenated back into a (q_len, d) matrix."
    (require-strict-tensors 'multihead-attention-core Q K V)
    (let* ((dtype (tensor-dtype Q))
           (q-len (car (tensor-shape Q)))
           (kv-len (car (tensor-shape K)))
           (d (cadr (tensor-shape Q)))
           (hs (quotient d n-heads))
           (scale (/ 1.0 (sqrt (exact->inexact hs))))
           (mask (and causal? (causal-mask q-len kv-len dtype))))
      (concat-columns
       (map (lambda (h)
              (let* ((qh (slice-columns Q (* h hs) hs))
                     (kh (slice-columns K (* h hs) hs))
                     (vh (slice-columns V (* h hs) hs))
                     (scores (scale-op (matmul-op qh (transpose-tensor kh '(1 0)))
                                       scale))
                     (masked (if mask (add scores mask) scores))
                     (probs (softmax masked axis: -1)))
                (matmul-op probs vh)))
            (iota n-heads)))))

  (define (scaled-dot-product-attention Q K V head-size seq-len #!key (causal? #f))
    "Scaled dot-product attention on head-shaped tensors.

     Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V, per head.

     Args:
       Q: (query_len, n_heads, head_size)
       K: (kv_len, n_heads, head_size)
       V: (kv_len, n_heads, head_size)
       head-size: Dimension of each head
       seq-len: Query length (must equal query_len)
       causal?: Mask keys that come after each query

     Returns:
       (query_len, n_heads, head_size), differentiable in Q, K and V."
    (let* ((q-shape (tensor-shape Q))
           (q-len (car q-shape))
           (n-heads (cadr q-shape))
           (d (* n-heads head-size))
           (kv-len (car (tensor-shape K))))
      (unless (= seq-len q-len)
        (error 'scaled-dot-product-attention "seq-len differs from query length"
               seq-len q-len))
      (reshape (multihead-attention-core (reshape Q (list q-len d))
                                         (reshape K (list kv-len d))
                                         (reshape V (list kv-len d))
                                         n-heads causal?: causal?)
               q-shape)))

  ;;; ==================================================================
  ;;; Lazy attention
  ;;;
  ;;; Self-attention on lazy tensors (nanograd-array-morphisms), built as
  ;;; one array-morphisms graph: the heads of a batch are regrouped into
  ;;; (b * n_heads, seq_len, head_size) and one head's attention is
  ;;; lifted over that first axis, so all heads of all examples are
  ;;; computed together.  RoPE and the causal mask enter as constants.
  ;;; The gradients of the lifted part are derived from the program by
  ;;; the compiled functions of nanograd-array-morphisms (make-am-function).
  ;;; ==================================================================

  (define (typed-ref v dtype i)
    (case dtype ((f32) (f32vector-ref v i)) ((f64) (f64vector-ref v i))))

  (define (constant-matrix rows cols dtype f)
    "A (ROWS, COLS) constant of DTYPE whose element (r, c) is (F r c)."
    (let ((data (with-dtype dtype (vec (* rows cols) 0.0))))
      (do ((r 0 (+ r 1))) ((= r rows))
        (do ((c 0 (+ c 1))) ((= c cols))
          (with-dtype dtype (elt-set! data (+ (* r cols) c) (exact->inexact (f r c))))))
      (make-morphism data (list rows cols) dtype)))

  (define (rope-cos-sin rope seq-len d start-pos dtype)
    "(values C S), (SEQ-LEN, D) constants: at row t and column j, the
     cosine and sine of the RoPE angle for position START-POS + t and pair
     index (j mod head_size) / 2, read from the tables of ROPE."
    (let* ((hs (rope-head-size rope))
           (freqs (list->vector
                   (map (lambda (t)
                          (let-values (((cs sn) (get-frequencies rope (+ start-pos t))))
                            (cons cs sn)))
                        (iota seq-len))))
           (pair (lambda (c) (quotient (modulo c hs) 2))))
      (unless (<= (+ start-pos seq-len) (rope-max-seq-len rope))
        (error 'attention "position exceeds RoPE table" (+ start-pos seq-len)))
      (values (constant-matrix seq-len d dtype
                               (lambda (t c) (typed-ref (car (vector-ref freqs t)) dtype (pair c))))
              (constant-matrix seq-len d dtype
                               (lambda (t c) (typed-ref (cdr (vector-ref freqs t)) dtype (pair c)))))))

  (define (rope-pair-swap d dtype)
    "P (D, D) with (x P)_2i = -x_2i+1 and (x P)_2i+1 = x_2i, so that the
     RoPE rotation of a row x is x C + (x P) S."
    (constant-matrix d d dtype
                     (lambda (r c)
                       (cond ((and (even? c) (= r (+ c 1))) -1.0)
                             ((and (odd? c) (= r (- c 1))) 1.0)
                             (else 0.0)))))

  (define (softmax-rows-morph s)
    "Softmax over the last axis of the 2-D morphism S, with the row
     maximum subtracted first; the gradient passes nothing through the
     maximum, which leaves it unchanged since softmax is invariant under a
     shift of each row."
    (let* ((m (morph-reduce 'max s '(1) #t))
           (e (morph-exp (morph- s m))))
      (morph/ e (morph-reduce 'sum e '(1) #t))))

  (define (lazy-multihead-attention q k v n-heads rope position causal?)
    "Multi-head attention on the lazy tensors Q, K, V of shape (b,
     seq_len, d): per example and head h (columns [h hs, (h+1) hs)),
       O_h = softmax(rope(Q_h) rope(K_h)^T / sqrt(hs) + M) V_h,
     with RoPE when ROPE is a table (rows at positions POSITION + t) and M
     the causal mask when CAUSAL? is true.  Returns the heads
     concatenated back into a lazy (b, seq_len, d) tensor."
    (let* ((shape (tensor-shape q))
           (b (car shape))
           (l (cadr shape))
           (d (caddr shape))
           (dtype (tensor-dtype q))
           (hs (quotient d n-heads))
           (scale (morph-from-list (list (/ 1.0 (sqrt (exact->inexact hs)))) '(1) dtype))
           (rotate
            (if rope
                (let-values (((C S) (rope-cos-sin rope l d position dtype)))
                  (let ((c (am:make-var C #f))
                        (s (am:make-var S #f))
                        (p (am:make-var (rope-pair-swap d dtype) #f)))
                    (lambda (x)
                      (am:var+ (am:var* x c)
                               (am:var* (am:var-reshape (am:var-matmul (am:var-reshape x (list (* b l) d)) p)
                                                        (list b l d))
                                        s)))))
                (lambda (x) x)))
           (heads (lambda (x)
                    (am:var-reshape (am:var-transpose (am:var-reshape x (list b l n-heads hs)) '(0 2 1 3))
                                    (list (* b n-heads) l hs))))
           (mask (and causal? (make-morphism (tensor-data (causal-mask l l dtype)) (list l l) dtype)))
           (head (lambda (qh kh vh)
                   (let ((scores (morph* (morph-matmul qh (morph-transpose kh '(1 0))) scale)))
                     (morph-matmul (softmax-rows-morph (if mask (morph+ scores mask) scores)) vh))))
           (o (am:var-lift head 2
                           (heads (rotate (lazy-tensor-morph-variable q)))
                           (heads (rotate (lazy-tensor-morph-variable k)))
                           (heads (lazy-tensor-morph-variable v)))))
      (get-or-make-lazy
       (am:var-reshape (am:var-transpose (am:var-reshape o (list b n-heads l hs)) '(0 2 1 3))
                       (list b l d)))))

  ;;; ==================================================================
  ;;; Multi-Head Self-Attention with RoPE
  ;;; ==================================================================

  ;; Output of the stateless child spec CHILD of a composite with
  ;; variables VARS.
  (define (child-output child vars x)
    (let-values (((y state) (layer-apply child (child-vars vars (spec-name child)) x)))
      y))

  (define (rope->config rope)
    (and rope
         `((max-seq-len . ,(rope-max-seq-len rope))
           (head-size . ,(rope-head-size rope))
           (base . ,(rope-base rope)))))

  (define (config->rope c dtype)
    (and c
         (make-rope-embedding (config-ref c 'max-seq-len) (config-ref c 'head-size)
                              base: (config-ref c 'base) dtype: dtype)))

  (define-predicate attention-spec?)

  (define (make-attention-spec d-model n-heads
                               #!key
                               (rope #f)
                               (causal? #f)
                               (use-bias #t)
                               (init 'uniform)
                               (dtype 'f32)
                               (name 'attention))
    "Spec of multi-head self-attention with optional RoPE and causal
     masking, on a (seq_len, d_model) input:
       y = wo(attention(rope(wq x), rope(wk x), wv x))
     with N-HEADS heads of width d_model / n_heads.

     ROPE is a RoPE table from make-rope-embedding, or #f.  Variables:
     the dense layers wq, wk, wv, wo (d_model -> d_model), each with
     weight and, when USE-BIAS is true, bias.

     A batch input (b, seq_len, d_model) is attended in one step for all
     examples and heads (batched matrix products); positions attend only
     within their own example.

     layer-apply takes, besides training?:
       position:  absolute position of the first input row (default 0)
       kv-cache:  optional KV cache object; the keys and values of the
                  input are appended at POSITION and attention covers
                  the whole cached prefix
       layer-idx: the layer's index in the cache (default 0)
     The cache lives outside the variables; the spec is stateless."
    (unless (zero? (modulo d-model n-heads))
      (error 'make-attention-spec
             (format #f "d_model (~A) must be divisible by n_heads (~A)"
                     d-model n-heads)))
    (let* ((name (->spec-name name))
           (proj (lambda (n)
                   (make-dense-spec d-model d-model use-bias: use-bias
                                    init: init dtype: dtype name: n)))
           (wq (proj 'wq))
           (wk (proj 'wk))
           (wv (proj 'wv))
           (wo (proj 'wo))
           (children (list wq wk wv wo)))

      ;; The attention heads, before the output projection, of a batch
      ;; INPUT (b, seq_len, d_model), all examples and heads at once: the
      ;; projections are regrouped into (b * n_heads, seq_len, head_size),
      ;; the scores and the weighted values are batched matrix products,
      ;; and the softmax runs over the rows of all score matrices.
      ;; Positions attend only within their own example.
      (define (batch-attention vars input position)
        (let* ((shape (tensor-shape input))
               (b (car shape))
               (l (cadr shape))
               (hs (quotient d-model n-heads))
               (bh (* b n-heads))
               (q (child-output wq vars input))
               (k (child-output wk vars input))
               (v (child-output wv vars input))
               (q-rot (if rope (rope-rotate-rows q rope position) q))
               (k-rot (if rope (rope-rotate-rows k rope position) k))
               (heads (lambda (t)
                        (reshape (transpose-tensor (reshape t (list b l n-heads hs)) '(0 2 1 3))
                                 (list bh l hs))))
               (scores (scale-op (batched-matmul (heads q-rot)
                                                 (transpose-tensor (heads k-rot) '(0 2 1)))
                                 (/ 1.0 (sqrt (exact->inexact hs)))))
               (masked (if causal?
                           (add scores (repeated-causal-mask bh l (tensor-dtype input)))
                           scores))
               (probs (reshape (softmax (reshape masked (list (* bh l) l)) axis: -1)
                               (list bh l l)))
               (o (batched-matmul probs (heads v))))
          (reshape (transpose-tensor (reshape o (list b n-heads l hs)) '(0 2 1 3))
                   (list b l d-model))))

      (object
       ((spec? self) #t)
       ((attention-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'attention)
       ((layer-input-size self) d-model)
       ((layer-output-size self) d-model)

       ((layer-init self #!key (rng #f))
        (init-children children rng))

       ((layer-apply self vars input #!key (training? #f) (position 0)
                     (kv-cache #f) (layer-idx 0))
        (cond
         ((lazy-tensor? input)
          (when kv-cache
            (error 'attention "a KV cache needs strict tensors"))
          (let* ((shape (tensor-shape input))
                 (batch (if (> (length shape) 2) input (reshape input (cons 1 shape))))
                 (heads (lazy-multihead-attention (child-output wq vars batch)
                                                  (child-output wk vars batch)
                                                  (child-output wv vars batch)
                                                  n-heads rope position causal?))
                 (y (child-output wo vars heads)))
            (values (if (> (length shape) 2) y (reshape y shape))
                    (vars-state vars))))
         ((> (length (tensor-shape input)) 2)
          (when kv-cache
            (error 'attention "a KV cache needs a single (seq_len, d_model) input"))
          (values (child-output wo vars (batch-attention vars input position))
                  (vars-state vars)))
         (else
            (let* ((q (child-output wq vars input))
                   (k (child-output wk vars input))
                   (v (child-output wv vars input))
                   (q-rot (if rope (rope-rotate-rows q rope position) q))
                   (k-rot (if rope (rope-rotate-rows k rope position) k)))
              (let-values (((k-all v-all)
                            (if kv-cache
                                (let ((t (car (tensor-shape input))))
                                  (cache-kv-pair! kv-cache layer-idx k-rot v position)
                                  (let-values (((kc vc) (get-cached-kv kv-cache layer-idx
                                                                       (+ position t -1))))
                                    (values (reshape kc (list (+ position t) d-model))
                                            (reshape vc (list (+ position t) d-model)))))
                                (values k-rot v))))
                (values (child-output wo vars (multihead-attention-core q-rot k-all v-all n-heads
                                                                        causal?: causal?))
                        (vars-state vars)))))))

       ((layer-config self)
        `((type . attention)
          (name . ,name)
          (d-model . ,d-model)
          (n-heads . ,n-heads)
          (rope . ,(rope->config rope))
          (causal? . ,causal?)
          (use-bias . ,use-bias)
          (init . ,init)
          (dtype . ,dtype))))))

  (register-spec-type!
   'attention
   (lambda (c)
     (make-attention-spec (config-ref c 'd-model) (config-ref c 'n-heads)
                          rope: (config->rope (config-ref c 'rope) (config-ref c 'dtype))
                          causal?: (config-ref c 'causal?)
                          use-bias: (config-ref c 'use-bias)
                          init: (config-ref c 'init)
                          dtype: (config-ref c 'dtype)
                          name: (config-ref c 'name))))

  (define-predicate multihead-attention?)

  (define (make-multihead-attention d-model n-heads
                                   #!key
                                   (rope #f)
                                   (causal? #f)
                                   (dtype 'f32)
                                   (name "MultiHeadAttention"))
    "Multi-head self-attention with optional RoPE and causal masking,
     bound to fresh variables.  See make-attention-spec.

     Forward args:
       input: (seq_len, d_model) tensor
       position: Absolute position of the first input row
       kv-cache: Optional KV cache object
       layer-idx: Layer index (for caching)"
    (let ((layer (bind-init (make-attention-spec d-model n-heads rope: rope
                                                 causal?: causal? dtype: dtype
                                                 name: name))))
      (object-with-ancestors ((base layer))
        ((multihead-attention? self) #t))))

  ;;; ==================================================================
  ;;; Feed-Forward Network (SwiGLU)
  ;;; ==================================================================

  (define-predicate ffn-block?)

  (define (make-ffn-block d-model d-ff #!key (dtype 'f32) (name "FFN"))
    "Feed-forward network with SwiGLU activation, bound to fresh
     variables:

     FFN(x) = W2 (SiLU(W1 x) . W3 x)

     where . is element-wise multiplication and W1, W3 map D-MODEL to
     D-FF.  See make-swiglu-spec."
    (let ((layer (bind-init (make-swiglu-spec d-model hidden-dim: d-ff
                                              dtype: dtype name: name))))
      (object-with-ancestors ((base layer))
        ((ffn-block? self) #t))))

  ;;; ==================================================================
  ;;; Transformer Block
  ;;; ==================================================================

  (define-predicate transformer-block-spec?)

  (define (make-transformer-block-spec d-model n-heads d-ff
                                       #!key
                                       (rope #f)
                                       (causal? #f)
                                       (use-bias #t)
                                       (learnable-norm #t)
                                       (norm-position 'pre)
                                       (eps 1e-5)
                                       (init 'uniform)
                                       (dtype 'f32)
                                       (name 'transformer-block))
    "Spec of one transformer block: self-attention A (make-attention-spec)
     and a SwiGLU feed-forward network F with hidden size D-FF, with
     RMSNorms N1, N2.  The input is (seq_len, d_model) or a batch
     (b, seq_len, d_model).

     NORM-POSITION 'pre:   h = x + A(N1(x)),   y = h + F(N2(h))
     NORM-POSITION 'post:  h = N1(x + A(x)),   y = N2(h + F(h))

     LEARNABLE-NORM false gives RMSNorm without weight; EPS is its
     epsilon.  USE-BIAS applies to every dense layer.  layer-apply takes
     the attention keywords position:, kv-cache: and layer-idx:.

     Variables, in this order: norm1, norm2, attn, ffn."
    (unless (memq norm-position '(pre post))
      (error 'make-transformer-block-spec "norm-position must be 'pre or 'post"
             norm-position))
    (let* ((name (->spec-name name))
           (norm1 (make-rmsnorm-spec d-model learnable-weight: learnable-norm eps: eps
                                     dtype: dtype name: 'norm1))
           (norm2 (make-rmsnorm-spec d-model learnable-weight: learnable-norm eps: eps
                                     dtype: dtype name: 'norm2))
           (attn (make-attention-spec d-model n-heads rope: rope causal?: causal?
                                      use-bias: use-bias init: init dtype: dtype
                                      name: 'attn))
           (ffn (make-swiglu-spec d-model hidden-dim: d-ff use-bias: use-bias
                                  init: init dtype: dtype name: 'ffn))
           (children (list norm1 norm2 attn ffn)))
      (object
       ((spec? self) #t)
       ((transformer-block-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'transformer-block)
       ((layer-input-size self) d-model)
       ((layer-output-size self) d-model)

       ((layer-init self #!key (rng #f))
        (init-children children rng))

       ((layer-apply self vars x #!key (training? #f) (position 0)
                     (kv-cache #f) (layer-idx 0))
        (define (sub spec state input)
          (apply-child spec vars state input training?))
        (define (attend state input)
          (apply-child attn vars state input training?
                       position: position kv-cache: kv-cache layer-idx: layer-idx))
        (case norm-position
          ((pre)
           (let*-values (((n1 s) (sub norm1 (vars-state vars) x))
                         ((a s) (attend s n1))
                         ((h) (add x a))
                         ((n2 s) (sub norm2 s h))
                         ((f s) (sub ffn s n2)))
             (values (add h f) s)))
          (else
           (let*-values (((a s) (attend (vars-state vars) x))
                         ((h s) (sub norm1 s (add x a)))
                         ((f s) (sub ffn s h))
                         ((y s) (sub norm2 s (add h f))))
             (values y s)))))

       ((layer-config self)
        `((type . transformer-block)
          (name . ,name)
          (d-model . ,d-model)
          (n-heads . ,n-heads)
          (d-ff . ,d-ff)
          (rope . ,(rope->config rope))
          (causal? . ,causal?)
          (use-bias . ,use-bias)
          (learnable-norm . ,learnable-norm)
          (norm-position . ,norm-position)
          (eps . ,eps)
          (init . ,init)
          (dtype . ,dtype))))))

  (register-spec-type!
   'transformer-block
   (lambda (c)
     (make-transformer-block-spec (config-ref c 'd-model) (config-ref c 'n-heads)
                                  (config-ref c 'd-ff)
                                  rope: (config->rope (config-ref c 'rope)
                                                      (config-ref c 'dtype))
                                  causal?: (config-ref c 'causal?)
                                  use-bias: (config-ref c 'use-bias)
                                  learnable-norm: (config-ref c 'learnable-norm)
                                  norm-position: (config-ref c 'norm-position)
                                  eps: (config-ref c 'eps)
                                  init: (config-ref c 'init)
                                  dtype: (config-ref c 'dtype)
                                  name: (config-ref c 'name))))

  (define-predicate transformer-block?)

  (define (make-transformer-block d-model n-heads d-ff
                                 #!key
                                 (rope #f)
                                 (causal? #f)
                                 (dtype 'f32)
                                 (name "TransformerBlock"))
    "Single pre-norm transformer block with attention and a SwiGLU
     feed-forward network, bound to fresh variables.  See
     make-transformer-block-spec."
    (let ((layer (bind-init (make-transformer-block-spec d-model n-heads d-ff
                                                         rope: rope
                                                         causal?: causal?
                                                         dtype: dtype
                                                         name: name))))
      (object-with-ancestors ((base layer))
        ((transformer-block? self) #t))))

  ;;; ==================================================================
  ;;; Complete Transformer
  ;;; ==================================================================

  (define-predicate transformer?)

  (define (make-transformer vocab-size max-seq-len d-model n-layers n-heads
                            #!key
                            (d-ff #f)
                            (use-rope? #t)
                            (rope-base 10000.0)
                            (causal? #t)
                            (dtype 'f32)
                            (name "Transformer"))
    "Complete Transformer model with token embeddings and stacked blocks.

     Args:
       vocab-size: Size of vocabulary
       max-seq-len: Maximum sequence length
       d-model: Model dimension
       n-layers: Number of transformer blocks
       n-heads: Number of attention heads
       d-ff: Feed-forward hidden dimension (default: 4 * d_model)
       use-rope?: Whether to use RoPE (default: #t)
       rope-base: Base for RoPE frequencies
       causal?: Causal (autoregressive) attention (default: #t)
       dtype: Data type

     Parameters, in order: token embedding (vocab, d_model), final norm
     weight, then for each block its norm weights, attention and FFN
     parameters.  The output projection reuses the token embedding."

    (let* ((d-ff-actual (or d-ff (* 4 d-model)))
           (head-size (quotient d-model n-heads))

           (token-embedding
            (let* ((emb-size (* vocab-size d-model))
                   (emb-data (with-dtype dtype
                               (let ((v (vec emb-size 0.0)))
                                 (do ((i 0 (+ i 1)))
                                     ((= i emb-size) v)
                                   (elt-set! v i
                                            (* 0.02 (- (pseudo-random-real) 0.5))))))))
              (case dtype
                ((f32) (make-tensor32 emb-data (list vocab-size d-model)))
                ((f64) (make-tensor64 emb-data (list vocab-size d-model))))))

           (rope (and use-rope?
                      (make-rope-embedding max-seq-len head-size
                                           base: rope-base
                                           dtype: dtype)))

           (blocks (map (lambda (i)
                          (make-transformer-block d-model n-heads d-ff-actual
                                                  rope: rope
                                                  causal?: causal?
                                                  dtype: dtype
                                                  name: (sprintf "~A-Block~A"
                                                                 name i)))
                        (iota n-layers)))

           (final-norm-weight (make-ones-parameter d-model dtype)))

      (object
       ((layer? self) #t)
       ((transformer? self) #t)
       ((layer-name self) name)

       ((forward self tokens #!key (kv-cache #f))
        "Forward pass through the transformer.

         Args:
           tokens: List of token ids, or a tensor of ids
           kv-cache: Optional KV cache for generation.  The tokens are
             placed after the positions already in the cache.

         Returns:
           Without a cache, logits of shape (seq_len, vocab_size).
           With a cache, logits of the last token, shape (vocab_size)."
        (let* ((token-list (if (tensor? tokens) (tensor->list tokens) tokens))
               (seq-len (length token-list))
               (start (if kv-cache (kv-cache-length kv-cache) 0))
               (hidden (let loop ((bs blocks) (i 0)
                                  (x (embedding-lookup token-embedding token-list)))
                         (if (null? bs)
                             x
                             (loop (cdr bs) (+ i 1)
                                   (forward (car bs) x
                                            position: start
                                            kv-cache: kv-cache
                                            layer-idx: i)))))
               (normed (rmsnorm hidden final-norm-weight)))
          (if kv-cache
              (matmul-op token-embedding
                         (reshape (slice-tensor normed (- seq-len 1) 1)
                                  (list d-model)))
              (matmul-op normed (transpose-tensor token-embedding '(1 0))))))

       ((parameters self)
        (append (list token-embedding final-norm-weight)
                (append-map parameters blocks)))

       ((zero-grad-layer! self)
        (zero-grad! token-embedding)
        (zero-grad! final-norm-weight)
        (for-each zero-grad-layer! blocks))

       ((set-training-mode! self train?) (void))
       ((set-eval-mode! self) (void)))))

) ;; end module
