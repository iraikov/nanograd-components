;;; test-lazy-specs.scm
;;;
;;; The layer specs of nanograd-components applied to lazy tensors
;;; (nanograd-array-morphisms): for each spec and the option
;;; combinations TRM uses plus the defaults, the outputs and the
;;; parameter gradients of a compiled function (make-am-function, with
;;; the variable tree as an argument) equal those of the strict spec.
;;; The loss is sum(y * y).  Also: a TRM-shaped body (embedding, two
;;; post-norm SwiGLU mixer blocks, a dense head), and the strict helpers
;;; that have no lazy version refusing lazy tensors.

(import scheme (chicken base) (chicken condition) (chicken format))
(import test)
(import (only srfi-1 iota every list-tabulate make-list))
(import srfi-4)
(import (only array-morphisms-core morph-from-list))
(import (prefix array-morphisms-grad am:))
(import nanograd-autograd)
(import nanograd-spec)
(import nanograd-layer)
(import nanograd-blocks)
(import nanograd-mlp-mixer)
(import nanograd-transformer)
(import nanograd-array-morphisms)

;;; ==================================================================
;;; Helpers
;;; ==================================================================

(define tol 1e-10)

(define (close? a b)
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (values-of t) (f64vector->list (tensor-data t)))

(define (grad-of t)
  (let ((g (tensor-grad t)))
    (if g (f64vector->list g) (make-list (apply * (tensor-shape t)) 0.0))))

(define (input-of shape offset)
  (make-base-tensor (list->f64vector (list-tabulate (apply * shape)
                                                    (lambda (i) (+ offset (* 1.1 (sin (* 0.37 (+ i 1))))))))
                    shape 'f64 #f))

(define (ids-of shape vocab)
  (make-base-tensor (list->f64vector (list-tabulate (apply * shape)
                                                    (lambda (i) (exact->inexact (modulo (* 3 i) vocab)))))
                    shape 'f64 #f))

;; Applies SPEC with variables from SEED to INPUT on the strict path and
;; through a compiled function on the lazy path.  True when the outputs
;; and every parameter gradient agree.
(define (lazy-same-as-strict? spec input #!key (seed 11) (apply-spec layer-apply))
  (let* ((vars (layer-init spec rng: (make-rng seed)))
         (f (make-am-function
             (lambda (args)
               (let-values (((y state) (apply-spec spec (cdr (assq 'vars args)) (cdr (assq 'x args)))))
                 (let ((v (lazy-tensor-morph-variable y)))
                   `((loss . ,(am:var-sum (am:var* v v))) (y . ,y)))))
             wrt: '(vars) loss: 'loss)))
    (let-values (((outs grads) (am-function-call f `((vars . ,vars) (x . ,input)))))
      (for-each zero-grad! (tree-leaves (vars-params vars)))
      (let-values (((y state) (apply-spec spec vars input)))
        (backward! (sum-tensor (mul y y)))
        (and (equal? (tensor-shape (cdr (assq 'y outs))) (tensor-shape y))
             (close? (values-of (cdr (assq 'y outs))) (values-of y))
             (let ((g (vars-params (cdr (assq 'vars grads)))))
               (every (lambda (path)
                        (let ((gp (tree-ref g path)))
                          (or (not gp)
                              (close? (values-of gp) (grad-of (tree-ref (vars-params vars) path))))))
                      (map car (tree-paths (vars-params vars))))))))))

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

(define L 6)
(define D 8)
(define shapes `((,L ,D) (2 ,L ,D)))

;;; ==================================================================
;;; Tests
;;; ==================================================================

(test-group "normalizations"
  (for-each
   (lambda (shape)
     (test-assert (sprintf "rmsnorm with weight, ~a" shape)
       (lazy-same-as-strict? (make-rmsnorm-spec D dtype: 'f64) (input-of shape 0.1)))
     (test-assert (sprintf "rmsnorm without weight, ~a" shape)
       (lazy-same-as-strict? (make-rmsnorm-spec D learnable-weight: #f eps: 1e-5 dtype: 'f64)
                             (input-of shape 0.1)))
     (test-assert (sprintf "layer-norm, ~a" shape)
       (lazy-same-as-strict? (make-layer-norm-spec D dtype: 'f64) (input-of shape 0.1))))
   shapes))

(test-group "embedding"
  (for-each
   (lambda (ids-shape scale)
     (test-assert (sprintf "ids ~a, scale ~a" ids-shape scale)
       (lazy-same-as-strict? (make-embedding-spec 5 D scale: scale init: 'lecun-normal dtype: 'f64)
                             (ids-of ids-shape 5))))
   (list (list L) (list 2 L) (list 2 L))
   (list 1.0 1.0 (sqrt 8.0)))
  (test-assert "the table gradient adds repeated ids"
    (lazy-same-as-strict? (make-embedding-spec 3 D dtype: 'f64)
                          (make-base-tensor (f64vector 0.0 2.0 2.0 2.0 1.0 0.0) '(6) 'f64 #f))))

(test-group "feed-forward blocks"
  (for-each
   (lambda (shape)
     (test-assert (sprintf "mixer MLP, gelu, bias, ~a" shape)
       (lazy-same-as-strict? (make-mixer-mlp-spec D 12 dtype: 'f64) (input-of shape 0.1)))
     (test-assert (sprintf "mixer MLP, silu, no bias, ~a" shape)
       (lazy-same-as-strict? (make-mixer-mlp-spec D 12 activation: 'silu use-bias: #f
                                                  init: 'lecun-normal dtype: 'f64)
                             (input-of shape 0.1)))
     (test-assert (sprintf "swiglu, bias, ~a" shape)
       (lazy-same-as-strict? (make-swiglu-spec D hidden-dim: 12 dtype: 'f64) (input-of shape 0.1)))
     (test-assert (sprintf "swiglu, no bias, ~a" shape)
       (lazy-same-as-strict? (make-swiglu-spec D hidden-dim: 12 use-bias: #f init: 'lecun-normal
                                               dtype: 'f64)
                             (input-of shape 0.1))))
   shapes))

(test-group "token and channel mixing"
  (for-each
   (lambda (shape)
     (for-each
      (lambda (kind)
        (test-assert (sprintf "token mixing, ~a, ~a" kind shape)
          (lazy-same-as-strict? (make-token-mixing-spec L kind: kind hidden-dim: 10 dtype: 'f64)
                                (input-of shape 0.1)))
        (test-assert (sprintf "channel mixing, ~a, ~a" kind shape)
          (lazy-same-as-strict? (make-channel-mixing-spec D kind: kind mlp-hidden-dim: 12 dtype: 'f64)
                                (input-of shape 0.1))))
      '(gelu-mlp swiglu)))
   shapes))

(test-group "mixer block"
  (for-each
   (lambda (shape)
     (test-assert (sprintf "defaults: pre-norm, gelu, bias, learnable rmsnorm, ~a" shape)
       (lazy-same-as-strict? (make-mixer-block-spec L D dtype: 'f64) (input-of shape 0.1)))
     (test-assert (sprintf "TRM options: post-norm, swiglu, no bias, fixed rmsnorm, ~a" shape)
       (lazy-same-as-strict? (make-mixer-block-spec L D token-mlp: 'swiglu channel-mlp: 'swiglu
                                                    token-hidden-dim: 10 channel-hidden-dim: 12
                                                    use-bias: #f norm: 'rmsnorm learnable-norm: #f
                                                    norm-position: 'post eps: 1e-5
                                                    init: 'lecun-normal dtype: 'f64)
                             (input-of shape 0.1)))
     (test-assert (sprintf "layer norm, post-norm, ~a" shape)
       (lazy-same-as-strict? (make-mixer-block-spec L D norm: 'layernorm norm-position: 'post
                                                    dtype: 'f64)
                             (input-of shape 0.1))))
   shapes))

(test-group "attention"
  (let ((rope (make-rope-embedding 16 4 dtype: 'f64)))
    (for-each
     (lambda (shape)
       (test-assert (sprintf "no rope, not causal, ~a" shape)
         (lazy-same-as-strict? (make-attention-spec D 2 dtype: 'f64) (input-of shape 0.1)))
       (test-assert (sprintf "rope, not causal, no bias, ~a" shape)
         (lazy-same-as-strict? (make-attention-spec D 2 rope: rope use-bias: #f dtype: 'f64)
                               (input-of shape 0.1)))
       (test-assert (sprintf "rope, causal, ~a" shape)
         (lazy-same-as-strict? (make-attention-spec D 2 rope: rope causal?: #t dtype: 'f64)
                               (input-of shape 0.1))))
     shapes)
    (test-assert "rope from a start position"
      (lazy-same-as-strict? (make-attention-spec D 2 rope: rope causal?: #t dtype: 'f64)
                            (input-of (list L D) 0.1)
                            apply-spec: (lambda (spec vars x) (layer-apply spec vars x position: 3))))))

(test-group "transformer block"
  (let ((rope (make-rope-embedding 16 4 dtype: 'f64)))
    (for-each
     (lambda (shape)
       (test-assert (sprintf "defaults: pre-norm, ~a" shape)
         (lazy-same-as-strict? (make-transformer-block-spec D 2 12 dtype: 'f64) (input-of shape 0.1)))
       (test-assert (sprintf "TRM options: rope, post-norm, no bias, fixed norm, ~a" shape)
         (lazy-same-as-strict? (make-transformer-block-spec D 2 12 rope: rope use-bias: #f
                                                            learnable-norm: #f norm-position: 'post
                                                            init: 'lecun-normal dtype: 'f64)
                               (input-of shape 0.1))))
     shapes)))

(test-group "a TRM-shaped body"
  (let* ((block (lambda (name)
                  (make-mixer-block-spec 16 D token-mlp: 'swiglu channel-mlp: 'swiglu
                                         token-hidden-dim: 16 channel-hidden-dim: 16
                                         use-bias: #f learnable-norm: #f norm-position: 'post
                                         eps: 1e-5 init: 'lecun-normal dtype: 'f64 name: name)))
         (body (make-sequential-spec
                (list (make-embedding-spec 5 D init: 'lecun-normal scale: (sqrt 8.0)
                                           dtype: 'f64 name: 'embedding)
                      (block 'block0)
                      (block 'block1)
                      (make-dense-spec D 5 use-bias: #f init: 'lecun-normal dtype: 'f64 name: 'head))
                name: 'body)))
    (test-assert "batch of 3 problems of 16 tokens"
      (lazy-same-as-strict? body (ids-of '(3 16) 5)))))

(test-group "strict helpers refuse lazy tensors"
  (let ((lazy (get-or-make-lazy (am:make-var (morph-from-list (make-list 12 0.5) '(3 4) 'f64) #f)))
        (rope (make-rope-embedding 8 4 dtype: 'f64)))
    (test-assert "slice-columns" (raises? (lambda () (slice-columns lazy 0 2))))
    (test-assert "concat-columns" (raises? (lambda () (concat-columns (list lazy lazy)))))
    (test-assert "stack-examples" (raises? (lambda () (stack-examples (list lazy)))))
    (test-assert "rope-rotate-rows" (raises? (lambda () (rope-rotate-rows lazy rope 0))))
    (test-assert "multihead-attention-core"
      (raises? (lambda () (multihead-attention-core lazy lazy lazy 2))))
    (test-assert "embedding-lookup with a lazy table" (raises? (lambda () (embedding-lookup lazy '(0 1)))))))

(test-exit)
