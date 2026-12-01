;;;; blocks.scm - layer specs shared by the component models
;;;
;;; Specs (see nanograd-spec) for the small blocks that the MLP-Mixer
;;; and transformer models are built from: RMSNorm, LayerNorm, token
;;; embedding, the two-layer mixer MLP and the SwiGLU feed-forward
;;; network.  Each spec holds configuration only; layer-init creates
;;; its variables and layer-apply computes with any variables of the
;;; same names and shapes.  All blocks here are stateless.
;;;
;;; Composite blocks keep the variables of their dense layers under the
;;; layer names, for example (w1 (weight . W) (bias . b)).

(module nanograd-blocks
  (
   ;; Normalization
   make-rmsnorm-spec rmsnorm-spec?
   make-layer-norm-spec layer-norm-spec?
   make-norm-spec

   ;; Embedding
   make-embedding-spec embedding-spec?
   embedding-lookup

   ;; Feed-forward blocks
   make-mixer-mlp-spec mixer-mlp-spec?
   make-swiglu-spec swiglu-spec?
   swiglu-hidden-dim
   make-mlp-spec
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (srfi 1)
   (srfi 4)
   yasos
   blas
   nanograd-autograd
   nanograd-spec
   nanograd-layer
   (prefix array-morphisms-grad am:)
   (only nanograd-array-morphisms lazy-operand-var lazy-tensor-morph-variable get-or-make-lazy)
   )

  (include "with-dtype.scm")

  ;;; ==================================================================
  ;;; Normalization
  ;;; ==================================================================

  (define (normalized-size shape)
    "The feature count of a normalized shape given as an integer or a
     one-element list."
    (cond ((integer? shape) shape)
          ((and (list? shape) (= (length shape) 1)) (car shape))
          (else (error 'normalized-size
                       "normalization is over the last axis only" shape))))

  (define-predicate rmsnorm-spec?)

  (define (make-rmsnorm-spec shape
                             #!key
                             (learnable-weight #t)
                             (eps 1e-6)
                             (dtype 'f32)
                             (name 'rmsnorm))
    "Spec of RMSNorm over the last axis of size D (SHAPE, an integer or
     (D)):
       y = x / sqrt(mean(x^2) + EPS) * g

     With LEARNABLE-WEIGHT true, g is the parameter weight (D),
     initialized to ones; otherwise g is the constant 1 and the spec
     has no parameters."
    (let* ((name (->spec-name name))
           (d (normalized-size shape))
           (ones (make-filled-tensor (list d) 1.0 dtype requires-grad?: #f)))
      (object
       ((spec? self) #t)
       ((rmsnorm-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'rmsnorm)
       ((layer-input-size self) d)
       ((layer-output-size self) d)

       ((layer-init self #!key (rng #f))
        (make-vars (if learnable-weight
                       (list (cons 'weight (make-filled-tensor (list d) 1.0 dtype)))
                       '())
                   '()))

       ((layer-apply self vars x #!key (training? #f))
        (values (rmsnorm x (if learnable-weight
                               (tree-ref (vars-params vars) '(weight))
                               ones)
                         epsilon: eps)
                (vars-state vars)))

       ((layer-config self)
        `((type . rmsnorm)
          (name . ,name)
          (dim . ,d)
          (learnable-weight . ,learnable-weight)
          (eps . ,eps)
          (dtype . ,dtype))))))

  (register-spec-type!
   'rmsnorm
   (lambda (c)
     (make-rmsnorm-spec (config-ref c 'dim)
                        learnable-weight: (config-ref c 'learnable-weight)
                        eps: (config-ref c 'eps)
                        dtype: (config-ref c 'dtype)
                        name: (config-ref c 'name))))

  (define-predicate layer-norm-spec?)

  (define (make-layer-norm-spec shape
                                #!key
                                (eps 1e-6)
                                (dtype 'f32)
                                (name 'layer-norm))
    "Spec of LayerNorm over the last axis of size D (SHAPE, an integer
     or (D)):
       y = gamma * (x - mean(x)) / sqrt(var(x) + EPS) + beta
     Parameters gamma (D), initialized to ones, and beta (D), zeros."
    (let ((name (->spec-name name))
          (d (normalized-size shape)))
      (object
       ((spec? self) #t)
       ((layer-norm-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'layer-norm)
       ((layer-input-size self) d)
       ((layer-output-size self) d)

       ((layer-init self #!key (rng #f))
        (make-vars (list (cons 'gamma (make-filled-tensor (list d) 1.0 dtype))
                         (cons 'beta (make-filled-tensor (list d) 0.0 dtype)))
                   '()))

       ((layer-apply self vars x #!key (training? #f))
        (let ((params (vars-params vars)))
          (values (layer-norm x (tree-ref params '(gamma)) (tree-ref params '(beta))
                              epsilon: eps)
                  (vars-state vars))))

       ((layer-config self)
        `((type . layer-norm)
          (name . ,name)
          (dim . ,d)
          (eps . ,eps)
          (dtype . ,dtype))))))

  (register-spec-type!
   'layer-norm
   (lambda (c)
     (make-layer-norm-spec (config-ref c 'dim)
                           eps: (config-ref c 'eps)
                           dtype: (config-ref c 'dtype)
                           name: (config-ref c 'name))))

  (define (make-norm-spec kind d #!key (learnable-weight #t) (eps 1e-6)
                          (dtype 'f32) (name 'norm))
    "A normalization spec over D features selected by KIND: 'rmsnorm or
     'layernorm.  LEARNABLE-WEIGHT applies to RMSNorm only."
    (case kind
      ((rmsnorm) (make-rmsnorm-spec d learnable-weight: learnable-weight
                                    eps: eps dtype: dtype name: name))
      ((layernorm layer-norm) (make-layer-norm-spec d eps: eps dtype: dtype name: name))
      (else (error 'make-norm-spec "unknown normalization" kind))))

  ;;; ==================================================================
  ;;; Embedding
  ;;; ==================================================================

  (define (token->index t)
    "Token ids may arrive as flonums (from tensor->list)."
    (if (exact? t) t (inexact->exact (round t))))

  (define (embedding-lookup table tokens)
    "Rows of TABLE (vocab, d) selected by the token ids in TOKENS.
     Returns a (length TOKENS, d) tensor.  The backward pass adds each
     output row gradient into the table row it was copied from."
    (require-strict-tensors 'embedding-lookup table)
    (let* ((dtype (tensor-dtype table))
           (d (cadr (tensor-shape table)))
           (vocab (car (tensor-shape table)))
           (ids (map token->index tokens))
           (n (length ids))
           (src (tensor-data table))
           (out (with-dtype dtype (vec (* n d) 0.0)))
           (requires-grad? (tensor-requires-grad? table)))
      (let loop ((ids ids) (i 0))
        (unless (null? ids)
          (let ((t (car ids)))
            (unless (and (>= t 0) (< t vocab))
              (error 'embedding-lookup "token id out of range" t vocab))
            (with-dtype dtype
              (copy-to out src Xoffset: (* t d) Yoffset: (* i d) size: d))
            (loop (cdr ids) (+ i 1)))))
      (let ((result (make-base-tensor out (list n d) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn!
           result
           (lambda ()
             (let ((g (tensor-grad result))
                   (gt (with-dtype dtype (vec (* vocab d) 0.0))))
               (let loop ((ids ids) (i 0))
                 (unless (null? ids)
                   (let ((t (car ids)))
                     (do ((j 0 (+ j 1))) ((= j d))
                       (with-dtype dtype
                         (elt-set! gt (+ (* t d) j)
                                   (+ (elt-ref gt (+ (* t d) j))
                                      (elt-ref g (+ (* i d) j)))))))
                   (loop (cdr ids) (+ i 1))))
               (add-to-grad! table gt)))
           (list table)))
        result)))

  (define (token-ids tokens)
    "The token ids of TOKENS in row-major order and the shape they
     form: a list of ids has shape (n), a list of b lists of n ids has
     shape (b n), and a tensor has its own shape."
    (cond ((tensor? tokens)
           (values (tensor->list tokens) (tensor-shape tokens)))
          ((and (pair? tokens) (list? (car tokens)))
           (let ((n (length (car tokens))))
             (unless (every (lambda (row) (= (length row) n)) tokens)
               (error 'embedding "token lists of a batch differ in length"))
             (values (concatenate tokens) (list (length tokens) n))))
          (else (values tokens (list (length tokens))))))

  (define-predicate embedding-spec?)

  (define (make-embedding-spec vocab-size dim
                               #!key
                               (init 'uniform)
                               (scale 1.0)
                               (dtype 'f32)
                               (name 'embedding))
    "Spec of a token embedding: token ids to rows of a table, times
     SCALE.

     Parameter table (VOCAB-SIZE, DIM).  INIT selects its
     initialization: 'uniform, 0.02 (u - 1/2) as in nanograd-transformer,
     or 'lecun-normal, normal with deviation 1/sqrt(DIM) truncated at
     two deviations.  The input is a list of token ids, a list of
     equally long lists of ids (a batch), or a tensor of ids.  The
     output has the shape of the input followed by DIM: (n, DIM) for n
     ids, (b, n, DIM) for b lists or a (b, n) tensor.

     For a lazy tensor of ids the rows are gathered lazily (a gather of
     the table, whose gradient adds each output row into the table row it
     came from), with a lazy table or a strict one without gradients."
    (let ((name (->spec-name name)))
      (object
       ((spec? self) #t)
       ((embedding-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'embedding)
       ((layer-input-size self) vocab-size)
       ((layer-output-size self) dim)

       ((layer-init self #!key (rng #f))
        (let ((shape (list vocab-size dim)))
          (make-vars
           (list (cons 'table
                       (case init
                         ((uniform)
                          (make-sampled-tensor
                           shape dtype (lambda () (* 0.02 (- (rng-uniform rng) 0.5)))))
                         ((lecun-normal)
                          (let ((s (/ 1.0 (sqrt dim))))
                            (make-sampled-tensor
                             shape dtype (lambda () (* s (rng-truncated-normal rng 2.0))))))
                         (else (error 'make-embedding-spec
                                      "unknown initialization scheme" init)))))
           '())))

       ((layer-apply self vars tokens #!key (training? #f))
        (if (lazy-tensor? tokens)
            (let* ((table (lazy-operand-var 'embedding (tree-ref (vars-params vars) '(table))))
                   (rows (get-or-make-lazy
                          (am:var-gather table (lazy-tensor-morph-variable tokens) axis: 0))))
              (values (if (= scale 1.0) rows (scale-op rows scale))
                      (vars-state vars)))
            (let-values (((ids lead-shape) (token-ids tokens)))
              (let* ((rows (embedding-lookup (tree-ref (vars-params vars) '(table)) ids))
                     (shaped (if (= (length lead-shape) 1)
                                 rows
                                 (reshape rows (append lead-shape (list dim))))))
                (values (if (= scale 1.0) shaped (scale-op shaped scale))
                        (vars-state vars))))))

       ((layer-config self)
        `((type . embedding)
          (name . ,name)
          (vocab-size . ,vocab-size)
          (dim . ,dim)
          (init . ,init)
          (scale . ,scale)
          (dtype . ,dtype))))))

  (register-spec-type!
   'embedding
   (lambda (c)
     (make-embedding-spec (config-ref c 'vocab-size) (config-ref c 'dim)
                          init: (config-ref c 'init)
                          scale: (config-ref c 'scale)
                          dtype: (config-ref c 'dtype)
                          name: (config-ref c 'name))))

  ;;; ==================================================================
  ;;; Feed-forward blocks
  ;;; ==================================================================

  (define (activation-object name)
    (case name
      ((gelu) (make-gelu))
      ((silu) (make-silu))
      ((relu) (make-relu))
      ((tanh) (make-tanh))
      (else (error 'activation-object "unknown activation" name))))

  (define-predicate mixer-mlp-spec?)

  (define (make-mixer-mlp-spec input-dim hidden-dim
                               #!key
                               (activation 'gelu)
                               (use-bias #t)
                               (init 'uniform)
                               (dtype 'f32)
                               (name 'mixer-mlp))
    "Spec of the two-layer MLP of the MLP-Mixer:
       y = fc2(act(fc1 x))
     with fc1: INPUT-DIM -> HIDDEN-DIM, fc2: HIDDEN-DIM -> INPUT-DIM, and
     ACTIVATION 'gelu or 'silu (also 'relu, 'tanh).  Variables under
     fc1 and fc2, each a dense layer with weight and, when USE-BIAS is
     true, bias.  The MLP acts on the last axis of 1D or 2D input."
    (let* ((name (->spec-name name))
           (act (activation-object activation))
           (fc1 (make-dense-spec input-dim hidden-dim use-bias: use-bias
                                 init: init dtype: dtype name: 'fc1))
           (fc2 (make-dense-spec hidden-dim input-dim use-bias: use-bias
                                 init: init dtype: dtype name: 'fc2))
           (children (list fc1 fc2)))
      (object
       ((spec? self) #t)
       ((mixer-mlp-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'mixer-mlp)
       ((layer-input-size self) input-dim)
       ((layer-output-size self) input-dim)

       ((layer-init self #!key (rng #f))
        (init-children children rng))

       ((layer-apply self vars x #!key (training? #f))
        (let*-values (((h state) (apply-child fc1 vars (vars-state vars) x training?))
                      ((y state) (apply-child fc2 vars state (activation-forward act h)
                                              training?)))
          (values y state)))

       ((layer-config self)
        `((type . mixer-mlp)
          (name . ,name)
          (input-dim . ,input-dim)
          (hidden-dim . ,hidden-dim)
          (activation . ,activation)
          (use-bias . ,use-bias)
          (init . ,init)
          (dtype . ,dtype))))))

  (register-spec-type!
   'mixer-mlp
   (lambda (c)
     (make-mixer-mlp-spec (config-ref c 'input-dim) (config-ref c 'hidden-dim)
                          activation: (config-ref c 'activation)
                          use-bias: (config-ref c 'use-bias)
                          init: (config-ref c 'init)
                          dtype: (config-ref c 'dtype)
                          name: (config-ref c 'name))))

  (define (swiglu-hidden-dim dim expansion #!key (multiple-of 1))
    "The SwiGLU hidden size of the TRM and LLaMA reference code:
     round(EXPANSION * DIM * 2/3), rounded up to a multiple of
     MULTIPLE-OF.  For DIM 512, EXPANSION 4, MULTIPLE-OF 256 it is 1536."
    (let ((h (round (* (inexact->exact expansion) dim 2/3))))
      (* multiple-of (quotient (+ h multiple-of -1) multiple-of))))

  (define-predicate swiglu-spec?)

  (define (make-swiglu-spec dim
                            #!key
                            (hidden-dim #f)
                            (expansion-factor 4)
                            (use-bias #t)
                            (init 'uniform)
                            (dtype 'f32)
                            (name 'swiglu))
    "Spec of the SwiGLU feed-forward network:
       y = w2(silu(w1 x) * w3 x)
     where * is element-wise.  w1 and w3 map DIM to the hidden size H,
     w2 maps H back to DIM.  H is HIDDEN-DIM when given, otherwise
     EXPANSION-FACTOR * DIM (swiglu-hidden-dim computes the reference
     rule).  Variables under w1, w2 and w3, each a dense layer with
     weight and, when USE-BIAS is true, bias."
    (let* ((name (->spec-name name))
           (h (or hidden-dim (* expansion-factor dim)))
           (w1 (make-dense-spec dim h use-bias: use-bias init: init dtype: dtype name: 'w1))
           (w2 (make-dense-spec h dim use-bias: use-bias init: init dtype: dtype name: 'w2))
           (w3 (make-dense-spec dim h use-bias: use-bias init: init dtype: dtype name: 'w3))
           (children (list w1 w2 w3)))
      (object
       ((spec? self) #t)
       ((swiglu-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'swiglu)
       ((layer-input-size self) dim)
       ((layer-output-size self) dim)

       ((layer-init self #!key (rng #f))
        (init-children children rng))

       ((layer-apply self vars x #!key (training? #f))
        (let*-values (((gate state) (apply-child w1 vars (vars-state vars) x training?))
                      ((up state) (apply-child w3 vars state x training?))
                      ((y state) (apply-child w2 vars state (mul (silu gate) up) training?)))
          (values y state)))

       ((layer-config self)
        `((type . swiglu)
          (name . ,name)
          (dim . ,dim)
          (hidden-dim . ,h)
          (use-bias . ,use-bias)
          (init . ,init)
          (dtype . ,dtype))))))

  (register-spec-type!
   'swiglu
   (lambda (c)
     (make-swiglu-spec (config-ref c 'dim)
                       hidden-dim: (config-ref c 'hidden-dim)
                       use-bias: (config-ref c 'use-bias)
                       init: (config-ref c 'init)
                       dtype: (config-ref c 'dtype)
                       name: (config-ref c 'name))))

  (define (make-mlp-spec kind dim hidden-dim #!key (use-bias #t) (init 'uniform)
                         (dtype 'f32) (name 'mlp))
    "A feed-forward spec on DIM features with hidden size HIDDEN-DIM,
     selected by KIND: 'gelu-mlp (make-mixer-mlp-spec with GELU) or
     'swiglu (make-swiglu-spec)."
    (case kind
      ((gelu-mlp) (make-mixer-mlp-spec dim hidden-dim activation: 'gelu
                                       use-bias: use-bias init: init
                                       dtype: dtype name: name))
      ((swiglu) (make-swiglu-spec dim hidden-dim: hidden-dim use-bias: use-bias
                                  init: init dtype: dtype name: name))
      (else (error 'make-mlp-spec "unknown MLP kind" kind))))

) ;; end module
