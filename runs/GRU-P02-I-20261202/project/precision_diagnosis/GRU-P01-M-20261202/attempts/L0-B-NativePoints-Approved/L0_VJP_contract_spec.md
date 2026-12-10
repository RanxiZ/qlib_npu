# LOCAL specification: same-forward-state / same-realLoss-upstream L0 cell VJP

Purpose: isolate local derivative behavior from differences in forward trajectory and upstream propagation. This is a contract specification, not an executable approved experiment or a selected repair.

## Owning sources and reusable references

Production GRU_NPU.py:train_epoch/GRUModel.forward and npu_rnn.py:gru_layer_forward are bound in ../P02-L-SecondBatch-Approved/golden_frontier_map.{md,json}; reuse its nine-source map without rediscovery. integration/candidate.py:FullCompatibility.__call__ L0 wi.shape[1]==20 patches aten._thnn_fused_gru_cell to cell.apply; B bypasses that L0 substitution while retaining projections and L1 composition. controlled_sequence/real_sequence.py:read_cell validates manifest73f039b5 then loads actual cell.AlignedGRUCell. Actual target cell294add417 bytes and dependencies already preserved in that case's source_evidence; historical local988ad709 wrapper is not production proof. Current forward/backward save5H workspace; actual kernel derivative uses fmaf(-n,n,1), so mathematical expression identity does not assert identical rounding.

Reusable ../P02-L-SecondBatch-Approved/golden_math_reference.py:gru_cell_math and gru_cell_vjp_from_saved provide explicit mathematical contract only. Official ATen CUDA RNN.cu gru_cell_forward/backward and RNN.cpp GRUCell are mapped there; cuDNN private whole-GRU arithmetic remains distinct. Existing ATen cell7-output/3-shape native witnesses and existing native whole-GRU identity map retain their scopes. Fixed-U native witnesses do not become realLoss witnesses.

## Required tensor and identity boundary

Bind run/batch/sample order/seed, initial and all parameters to current frozen identities; bind layer0, rank0 and exact timestep t=0..19, batch800, H64. Projected i and g are [800,192], h_prev/h_next [800,64], biases [192], FP32 with shape/stride/device/byte SHA and actual projection precision policy recorded. Preserve projection/L1/closed RNA and ordinary stream contracts.

Gate order is r,z,n. i=x_t W_ih^T and g=h_prev W_hh^T precede biases. r=sigmoid(i_r+b_ir+g_r+b_hr); z analogous; n=tanh(i_n+b_in+r*(g_n+b_hn)); h_next=n+z*(h_prev-n). Reset multiplies recurrent candidate affine INCLUDING recurrent bias. Record actual fused rounding and saved r,z,n,h_prev,hn=(g_n+b_hn) producer/layout/precision, not tensors reconstructed under a different activation or rounding policy. 5H workspace's exact segment order must be bound to actual producer bytes before consumption, not assumed from its shape. Native cuDNN opaque reserve is not automatically this workspace.

Choose ONE identical saved-state tuple S and ONE identical incoming go=d(realLoss)/d(h_next_t) for both local derivative evaluations. Record go's producer graph, loss reduction/mask/labels/head weights, unchanged L1 and future recurrent contributions, exact time association and whether go is already the accumulated direct-plus-recurrent adjoint. Fixed U or independently propagated A/B go violates this control. No clipping or Adam may precede observation.

Required local outputs: di,dg [800,192], direct dh_prev [800,64], db_ih/db_hh [192], with bias reduction ordering specified separately. At mathematical level gz=go*(h_prev-n)*(1-z)*z; gin=go*(1-z)*(1-n*n); gr=gin*hn*(1-r)*r; di=(gr,gz,gin), dg=(gr,gz,gin*r), direct dh_prev=go*z. Full previous-state adjoint additionally includes dg W_hh; input adjoint di W_ih and parameter outer products must be labelled projection/composition outputs, not confused with the local direct dh_prev. Same operands/dtypes/reduction tree must be bound before any implementation-equivalence claim.

## Existing evidence versus missing producer bindings

Existing: exact current source/manifest, mathematical formula, controlled ATen cell witnesses, native forward point identities and FIFO163 A/B aggregate sensitivity. FIFO177 stores summaries/SHAs/selected values only, performs no backward and therefore produces no saved gate vectors or realLoss go. P2-06 trueLoss summaries exist but lack complete current initial/upstream vector binding. No repeated Golden mapping is required.

Missing for this exact contract: matched per-time projected operands and actual S bytes; native whole-GRU producer mapping to equivalent saved states/precision; exact current realLoss go vectors with producer/time/accumulation lineage; matched native local output vectors for that SAME S/go (or a declared inability to expose that boundary). Full SHA does not reconstruct any missing tensor. Neither mathematical autograd nor fixed-U ATen is a substitute for native cuDNN realLoss accumulation.

## Permitted next preparation and runtime conditions

Local-only preparation may define an identity manifest/schema and adapter design against existing bytes, list missing fields, and request a professional capability decision on exposing the native boundary. Do not generate a speculative repaired kernel or claim a completed executable witness from unavailable inputs. If native S/go cannot be exposed, report that limit and route through Primary/Scope for a different controlled question rather than infer equivalence.

Any future execution requires a concrete immutable source/input manifest, professional review of the exact control and observer effect, explicit user upload/device/A100/budget permission, frozen environment checks and unchanged exclusive FIFO guards. Current remaining runtime/upload/compile/A100/qrun/retry allowance is ZERO. No repeated A/B whole backward or same-point collection is authorized by this specification.
