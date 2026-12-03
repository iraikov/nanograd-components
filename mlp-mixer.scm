;; MLP-Mixer Implementation for Nanograd
;; Based on "MLP-Mixer: An all-MLP Architecture for Vision" (Tolstikhin et al., 2021)
;;
;; The blocks are specs (see nanograd-spec): token mixing, channel
;; mixing and the mixer block hold configuration only, and compute with
;; any variable tree of the right names and shapes.  The constructors
;; make-mixer-mlp, make-token-mixing-mlp, make-channel-mixing-mlp,
;; make-mlp-mixer-block, make-rmsnorm-layer and make-layer-norm return
;; the corresponding specs bound to freshly initialized variables.

(module nanograd-mlp-mixer
  (
   ;; Specs
   make-token-mixing-spec token-mixing-spec?
   make-channel-mixing-spec
   make-mixer-block-spec mixer-block-spec?

   ;; Core components (bound layers)
   make-mixer-mlp
   make-token-mixing-mlp
   make-channel-mixing-mlp
   
   ;; Block and model
   make-mlp-mixer-block
   make-mlp-mixer
   mlp-mixer?
   get-blocks
   num-blocks

   ;; Normalization layers
   make-rmsnorm-layer
   make-layer-norm
   )
  
  (import
   scheme
   (chicken base)
   (chicken format)
   (srfi 1)
   (srfi 4)
   yasos
   nanograd-autograd
   nanograd-spec
   nanograd-layer
   nanograd-blocks
   )

  (define-predicate mlp-mixer?)
  (define-operation (get-blocks mlp))
  (define-operation (num-blocks mlp))

  ;;; ==================================================================
  ;;; Token Mixing
  ;;; ==================================================================

  (define (swap-last-axes rank)
    "The axis permutation of a tensor of RANK axes (at least 2) that
     swaps the last two axes, for transpose-tensor."
    (append (iota (- rank 2)) (list (- rank 1) (- rank 2))))

  (define-predicate token-mixing-spec?)

  (define (make-token-mixing-spec seq-len
                                  #!key
                                  (kind 'gelu-mlp)
                                  (expansion-factor 4)
                                  (hidden-dim #f)
                                  (use-bias #t)
                                  (init 'uniform)
                                  (dtype 'f32)
                                  (name 'token-mix))
    "Spec of token mixing: an MLP across the SEQ-LEN positions of a
     (seq-len, d) input, applied to every feature column.

       y = transpose(mlp(transpose(x)))

     A batch (b, seq-len, d) is mixed example by example: the
     transposes swap the last two axes.

     KIND selects the MLP: 'gelu-mlp (fc1, GELU, fc2) or 'swiglu (w1, w2,
     w3).  Its hidden size is HIDDEN-DIM when given, otherwise
     EXPANSION-FACTOR * SEQ-LEN.  The variables are those of the MLP, for
     example (fc1 (weight . W1) (bias . b1)) (fc2 ...) with
     W1 (hidden, seq-len)."
    (let* ((name (->spec-name name))
           (h (or hidden-dim (* expansion-factor seq-len)))
           (mlp (make-mlp-spec kind seq-len h use-bias: use-bias init: init
                               dtype: dtype name: name)))
      (object
       ((spec? self) #t)
       ((token-mixing-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'token-mixing)

       ((layer-init self #!key (rng #f))
        (layer-init mlp rng: rng))

       ((layer-apply self vars x #!key (training? #f))
        (let ((swap (swap-last-axes (length (tensor-shape x)))))
          (let-values (((y state) (layer-apply mlp vars (transpose-tensor x swap)
                                               training?: training?)))
            (values (transpose-tensor y swap) state))))

       ((layer-config self)
        `((type . token-mixing)
          (name . ,name)
          (seq-len . ,seq-len)
          (kind . ,kind)
          (hidden-dim . ,h)
          (use-bias . ,use-bias)
          (init . ,init)
          (dtype . ,dtype))))))

  (register-spec-type!
   'token-mixing
   (lambda (c)
     (make-token-mixing-spec (config-ref c 'seq-len)
                             kind: (config-ref c 'kind)
                             hidden-dim: (config-ref c 'hidden-dim)
                             use-bias: (config-ref c 'use-bias)
                             init: (config-ref c 'init)
                             dtype: (config-ref c 'dtype)
                             name: (config-ref c 'name))))

  ;;; ==================================================================
  ;;; Channel Mixing
  ;;; ==================================================================

  (define (make-channel-mixing-spec hidden-dim
                                    #!key
                                    (kind 'gelu-mlp)
                                    (expansion-factor 4)
                                    (mlp-hidden-dim #f)
                                    (use-bias #t)
                                    (init 'uniform)
                                    (dtype 'f32)
                                    (name 'channel-mix))
    "Spec of channel mixing: an MLP over the HIDDEN-DIM features of each
     position of a (seq-len, hidden-dim) input.  KIND selects the MLP:
     'gelu-mlp or 'swiglu.  Its hidden size is MLP-HIDDEN-DIM when
     given, otherwise EXPANSION-FACTOR * HIDDEN-DIM.  The spec is the MLP
     spec itself (make-mixer-mlp-spec or make-swiglu-spec)."
    (make-mlp-spec kind hidden-dim (or mlp-hidden-dim (* expansion-factor hidden-dim))
                   use-bias: use-bias init: init dtype: dtype name: name))

  ;;; ==================================================================
  ;;; Mixer Block
  ;;; ==================================================================

  (define-predicate mixer-block-spec?)

  (define (make-mixer-block-spec seq-len hidden-dim
                                 #!key
                                 (token-mlp 'gelu-mlp)
                                 (channel-mlp 'gelu-mlp)
                                 (token-expansion 4)
                                 (channel-expansion 4)
                                 (token-hidden-dim #f)
                                 (channel-hidden-dim #f)
                                 (use-bias #t)
                                 (norm 'rmsnorm)
                                 (learnable-norm #t)
                                 (norm-position 'pre)
                                 (eps 1e-6)
                                 (init 'uniform)
                                 (dtype 'f32)
                                 (name 'mixer-block))
    "Spec of one MLP-Mixer block on a (SEQ-LEN, HIDDEN-DIM) input, or a
     batch (b, SEQ-LEN, HIDDEN-DIM) of them, with token mixing T,
     channel mixing C and normalizations N1, N2.

     NORM-POSITION 'pre (as in modern transformers):
       h = x + T(N1(x)),   y = h + C(N2(h))
     NORM-POSITION 'post (as in the TRM reference code):
       h = N1(x + T(x)),   y = N2(h + C(h))

     TOKEN-MLP and CHANNEL-MLP select 'gelu-mlp or 'swiglu; the hidden
     sizes are TOKEN-HIDDEN-DIM and CHANNEL-HIDDEN-DIM when given,
     otherwise the expansion factors times SEQ-LEN and HIDDEN-DIM.
     USE-BIAS applies to every dense layer.  NORM is 'rmsnorm or
     'layernorm; LEARNABLE-NORM false gives RMSNorm without weight; EPS
     is the normalization epsilon.  INIT selects the dense weight
     initialization ('uniform or 'lecun-normal).

     Variables, in this order: token-mix, channel-mix, norm1, norm2."
    (unless (memq norm-position '(pre post))
      (error 'make-mixer-block-spec "norm-position must be 'pre or 'post" norm-position))
    (let* ((name (->spec-name name))
           (token-mix (make-token-mixing-spec seq-len
                                              kind: token-mlp
                                              expansion-factor: token-expansion
                                              hidden-dim: token-hidden-dim
                                              use-bias: use-bias
                                              init: init
                                              dtype: dtype
                                              name: 'token-mix))
           (channel-mix (make-channel-mixing-spec hidden-dim
                                                  kind: channel-mlp
                                                  expansion-factor: channel-expansion
                                                  mlp-hidden-dim: channel-hidden-dim
                                                  use-bias: use-bias
                                                  init: init
                                                  dtype: dtype
                                                  name: 'channel-mix))
           (norm1 (make-norm-spec norm hidden-dim learnable-weight: learnable-norm
                                  eps: eps dtype: dtype name: 'norm1))
           (norm2 (make-norm-spec norm hidden-dim learnable-weight: learnable-norm
                                  eps: eps dtype: dtype name: 'norm2))
           (children (list token-mix channel-mix norm1 norm2)))
      (object
       ((spec? self) #t)
       ((mixer-block-spec? self) #t)
       ((spec-name self) name)
       ((spec-type self) 'mixer-block)
       ((layer-input-size self) hidden-dim)
       ((layer-output-size self) hidden-dim)

       ((layer-init self #!key (rng #f))
        (init-children children rng))

       ((layer-apply self vars x #!key (training? #f))
        (define (sub spec state input)
          (apply-child spec vars state input training?))
        (case norm-position
          ((pre)
           (let*-values (((n1 s) (sub norm1 (vars-state vars) x))
                         ((t s) (sub token-mix s n1))
                         ((h) (add x t))
                         ((n2 s) (sub norm2 s h))
                         ((c s) (sub channel-mix s n2)))
             (values (add h c) s)))
          (else
           (let*-values (((t s) (sub token-mix (vars-state vars) x))
                         ((h s) (sub norm1 s (add x t)))
                         ((c s) (sub channel-mix s h))
                         ((y s) (sub norm2 s (add h c))))
             (values y s)))))

       ((layer-config self)
        `((type . mixer-block)
          (name . ,name)
          (seq-len . ,seq-len)
          (hidden-dim . ,hidden-dim)
          (token-mlp . ,token-mlp)
          (channel-mlp . ,channel-mlp)
          (token-hidden-dim . ,(or token-hidden-dim (* token-expansion seq-len)))
          (channel-hidden-dim . ,(or channel-hidden-dim (* channel-expansion hidden-dim)))
          (use-bias . ,use-bias)
          (norm . ,norm)
          (learnable-norm . ,learnable-norm)
          (norm-position . ,norm-position)
          (eps . ,eps)
          (init . ,init)
          (dtype . ,dtype))))))

  (register-spec-type!
   'mixer-block
   (lambda (c)
     (make-mixer-block-spec (config-ref c 'seq-len) (config-ref c 'hidden-dim)
                            token-mlp: (config-ref c 'token-mlp)
                            channel-mlp: (config-ref c 'channel-mlp)
                            token-hidden-dim: (config-ref c 'token-hidden-dim)
                            channel-hidden-dim: (config-ref c 'channel-hidden-dim)
                            use-bias: (config-ref c 'use-bias)
                            norm: (config-ref c 'norm)
                            learnable-norm: (config-ref c 'learnable-norm)
                            norm-position: (config-ref c 'norm-position)
                            eps: (config-ref c 'eps)
                            init: (config-ref c 'init)
                            dtype: (config-ref c 'dtype)
                            name: (config-ref c 'name))))

  ;;; ==================================================================
  ;;; Bound layers
  ;;; ==================================================================

  (define (make-mixer-mlp input-dim hidden-dim #!key (dtype 'f32) (name "MixerMLP"))
    "Two-layer MLP with GELU activation, bound to fresh variables:
     Linear(input-dim -> hidden-dim) -> GELU -> Linear(hidden-dim -> input-dim).
     See make-mixer-mlp-spec.

     Example:
       (define mlp (make-mixer-mlp 128 512 dtype: 'f32))
       (define output (forward mlp input))"
    (bind-init (make-mixer-mlp-spec input-dim hidden-dim dtype: dtype name: name)))

  (define (make-token-mixing-mlp seq-len hidden-dim #!key (expansion-factor 4) (dtype 'f32)
                                 (name "TokenMixing"))
    "Token mixing MLP across the SEQ-LEN positions of a (seq-len,
     hidden-dim) input, with GELU and hidden size EXPANSION-FACTOR *
     SEQ-LEN, bound to fresh variables.  See make-token-mixing-spec.

     Example (TRM usage):
       ;; For a 6x6 grid flattened to 36 tokens
       (define token-mixer (make-token-mixing-mlp 36 128))
       (define mixed (forward token-mixer input))  ; input: (36, 128)"
    (bind-init (make-token-mixing-spec seq-len expansion-factor: expansion-factor
                                       dtype: dtype name: name)))

  (define (make-channel-mixing-mlp hidden-dim #!key (expansion-factor 4) (dtype 'f32)
                                   (name "ChannelMixing"))
    "Channel mixing MLP over the HIDDEN-DIM features of each position,
     with GELU and hidden size EXPANSION-FACTOR * HIDDEN-DIM, bound to
     fresh variables.  See make-channel-mixing-spec.

     Example:
       (define channel-mixer (make-channel-mixing-mlp 128))
       (define mixed (forward channel-mixer input))  ; input: (seq-len, 128)"
    (bind-init (make-channel-mixing-spec hidden-dim expansion-factor: expansion-factor
                                         dtype: dtype name: name)))

  (define (make-mlp-mixer-block seq-len 
                                hidden-dim
                                #!key 
                                (token-expansion 4)
                                (channel-expansion 4)
                                (use-rmsnorm #t)
                                (dtype 'f32)
                                (name "MixerBlock"))
    "One pre-norm MLP-Mixer block, bound to fresh variables:
       x -> Norm -> TokenMixing -> Add(x, .) -> Norm -> ChannelMixing -> Add(., .)
     with GELU MLPs and RMSNorm (USE-RMSNORM true) or LayerNorm.  See
     make-mixer-block-spec for the other configurations.

     Example - TRM with 6x6 grid:
       (define block (make-mlp-mixer-block 36 128  ; 36 patches, 128 features
                                          token-expansion: 4
                                          channel-expansion: 4))
       (define output (forward block input))"
    (bind-init (make-mixer-block-spec seq-len hidden-dim
                                      token-expansion: token-expansion
                                      channel-expansion: channel-expansion
                                      norm: (if use-rmsnorm 'rmsnorm 'layernorm)
                                      dtype: dtype
                                      name: name)))

  ;;; ==================================================================
  ;;; Full MLP-Mixer Model
  ;;; ==================================================================

  (define (make-mlp-mixer seq-len 
                          hidden-dim
                          n-blocks
                          #!key 
                          (token-expansion 4)
                          (channel-expansion 4)
                          (use-rmsnorm #t)
                          (dtype 'f32)
                          (name "MLPMixer"))
    "Create a full MLP-Mixer model with multiple blocks.
     
     Stacks n-blocks MLP-Mixer blocks sequentially. This is the complete
     MLP-Mixer architecture from the paper.
     
     Architecture:
       Input -> Block1 -> Block2 -> ... -> BlockN -> Output
     
     Each block does: RMSNorm -> TokenMix -> Skip -> RMSNorm -> ChannelMix -> Skip
     
     Parameters:
       seq-len           : Sequence length (number of tokens)
       hidden-dim        : Hidden dimension (features per token)
       n-blocks          : Number of mixer blocks to stack
       token-expansion   : Token mixing expansion factor
       channel-expansion : Channel mixing expansion factor
       use-rmsnorm       : Use RMSNorm (True) or LayerNorm (False)
       dtype             : Data type
       name              : Model name
     
     Returns: YASOS object with forward method
     
     Example - TRM network (2 blocks):
       (define mixer (make-mlp-mixer 
                       36        ; 6x6 grid = 36 patches
                       128       ; 128 features per patch
                       2         ; 2 blocks (TRM paper)
                       token-expansion: 4
                       channel-expansion: 4
                       use-rmsnorm: #t))
       
       (define output (forward mixer input))
     
     Example - Deeper model (4 blocks):
       (define mixer (make-mlp-mixer 36 128 4))
     "
    (let ((blocks (map (lambda (i)
                        (make-mlp-mixer-block seq-len hidden-dim
                                             token-expansion: token-expansion
                                             channel-expansion: channel-expansion
                                             use-rmsnorm: use-rmsnorm
                                             dtype: dtype
                                             name: (format "~A-Block~A" name i)))
                      (iota n-blocks))))
      
      (object

       ((mlp-mixer? self) #t)
       
       ;; Forward method - sequential application
       ((forward self input)
        (fold (lambda (block acc)
                (forward block acc))
              input
              blocks))
       
       ;; Parameters - all blocks
       ((parameters self)
        (apply append (map parameters blocks)))
       
       ;; Name
       ((layer-name self) name)
       
       ;; Layer protocol
       ((layer? self) #t)
       ((set-training-mode! self train?) (void))
       ((set-eval-mode! self) (void))

       ((zero-grad-layer! self)
        (for-each (lambda (block)
                    (zero-grad-layer! block)) blocks))
      
       ;; Access individual blocks
       ((get-blocks self) blocks)
       
       ;; Block count
       ((num-blocks self) n-blocks)
       )
      ))


  ;;; ==================================================================
  ;;; Normalization layers
  ;;; ==================================================================

  (define (make-layer-norm normalized-shape #!key (eps 1e-6) (dtype 'f32) (name "LayerNorm"))
    "LayerNorm over the last axis, bound to fresh variables:
     y = gamma * (x - mean(x)) / sqrt(var(x) + eps) + beta, per row,
     with learnable gamma (initialized to 1) and beta (initialized to 0).
     See make-layer-norm-spec."
    (bind-init (make-layer-norm-spec normalized-shape eps: eps dtype: dtype name: name)))

  (define (make-rmsnorm-layer normalized-shape #!key (eps 1e-6) (dtype 'f32) (name "RMSNorm"))
    "RMSNorm over the last axis with a learnable scale g (initialized to
     1), bound to fresh variables:
       y = x / RMS(x) * g,   RMS(x) = sqrt(mean(x^2) + eps)
     See make-rmsnorm-spec."
    (bind-init (make-rmsnorm-spec normalized-shape eps: eps dtype: dtype name: name)))

) ;; end module
