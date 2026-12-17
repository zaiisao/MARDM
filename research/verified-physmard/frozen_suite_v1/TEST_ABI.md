# Proposed public test ABI v1.0 (contract, not production source)

Namespace: `physmard_contract`. Tests import ONLY this interface, standard numerical/test packages and independently written fixture/oracle helpers. No repository paths, implementation private methods, introspection, hooks into opaque internals, checkpoint-derived expected outputs, or imports of target mathematical helpers as oracles. The implementation team supplies this interface as a thin facade over the real execution paths (not an alternative implementation for tests). Method names are proposed and frozen at handoff; interface changes require coordinator approval. A test-only adapter may inject explicit inputs or spy callbacks but must call the same production kernels.

## Conventions
Use torch tensors for actual values, NumPy/math/itertools or separately derived torch operations for independent expected values. Unless noted positional shapes follow SPECIFICATION. Optional RNG is torch.Generator; explicit noise/timesteps override it. All valid masks true=valid; padding masks true=ignore. Return dictionaries with named fields below; tuple alternatives may be agreed in writing before authoring. An empty stub must fail with NotImplementedError, never silently fabricate output. All stochastic neural modules set eval mode for deterministic tests unless testing dropout. `make_fixture` methods below are factories with deterministic parameter injection, not expected-value providers.

| API signature (conceptual) | Response / contract IDs |
|---|---|
| recover_world(motion, lengths, mean, sd) | joints [B,F,22,3]; KIN |
| split_feet(joints) | ankles,toes [B,2,F,3], side IDs [2B]; KIN |
| foot_frame(ankle,toe) | direction, up_normal, length, pitch; GEO |
| support_points(ankle,toe,geometry) | [...,F,3,3]; GEO |
| flat_pitch(geometry) | [...]; GEO |
| support_indices(states) | same shape integer; SEM |
| velocity_regimes(previous,current) | same broadcasted shape; integer enums FREE=0, STICK=1, SLIDE=2 at ABI boundary only; SEM |
| velocity_regime_scalar(previous,current) | Python int; SEM |
| scale_transform(raw) | named scale dict; OBS; raw keys: air_height_mean, air_height_sd, contact_height_sd, flat_pitch_sd, other_pitch_mean, other_pitch_sd, stick_speed_sd, slide_increment, free_increment |
| observation_scores(ankle,toe,geometry,lengths,scales,ground=0) | node [H,F,7], edge [H,F-1,7,7], H=foot examples; OBS |
| physics_from_joints(joints,geometry,states,lengths,scales,ground=0) | dictionary height_ss,pitch_ss,velocity_ss,height_nll,pitch_nll,velocity_nll [B]; B (direct geometry/scales detached) |
| physics_from_motion(motion,geometry,states,lengths,mean,sd,scales,timesteps) | dictionary containing above per-sequence values (if adapter exposes) and total scalar mean; B. Timesteps vary but no explicit weighting applied at this boundary. |
| gaussian_kl(q_mu,q_chol,p_mu,p_chol) | per-distribution scalar [H]; DIST |
| geometry_draw(mu,chol,epsilon) | drawn [H,6] or with leading draw axis; DIST |
| geometry_features(ankle,toe,lengths,feature_mean,feature_sd) | standardized [H,F,15], valid mask; DIST |
| weak_states(ankle,toe,lengths,geometry,h_threshold=.025,v_threshold=.12) | [H,F]; WEAK |
| fit_weak_counts(paths,lengths,K=7) | normalized log initial and log transition from add-one counts; WEAK |
| log_partition(log_init,log_node,log_edges,lengths,method="forward") | [H]; CHAIN; methods forward and scan |
| chain_marginals(log_init,log_node,log_edges,lengths) | gamma [H,F,K], xi [H,F-1,K,K], logZ [H]; CHAIN |
| path_score(log_init,log_node,log_transition,log_edge_obs,path,lengths) | [H] unnormalized path log-score; CHAIN |
| sample_paths(log_init,log_node,log_edges,lengths,draws,rng) | [draws,H,F]; CHAIN |
| posterior_fit_terms(q_mu,q_chol,p_mu,p_chol,geometry_draws,observation_fn,prior_fn,weak_paths,lengths,weak_weight) | loss mean over feet and per-foot C (logZ), KL, weak_nll; PRIOR. Callbacks map geometry draws to scores and priors, using actual P3 orchestration. |
| joint_posterior_terms(q_params,p_params,epsilon,observation_fn,prior_fn,lengths,path_rng,floor=.1) | geometry [B,2,6], paths [B,2,F], signed C, D, raw per-foot KL/logZ; OBJ. Callbacks map selected draw to scores/prior; no oracle-derived reductions in adapter. |
| distill_loss(teacher_node,teacher_edge,student_log_init,student_log_edges,lengths) | scalar mean NLL; PRIOR; detached teacher gamma/xi |
| make_geometry_encoder(anatomical_mean,anatomical_cov,feature_mean,feature_sd,small_config) | real module callable on ankle,toe,lengths,sides -> mu,chol; DIST |
| make_geometry_population(anatomical_mean,anatomical_cov,small_config) | real module callable on text,sides -> mu,chol; DIST |
| make_contact_prior(small_config) | real module callable on text,geometry,sides,frames -> log_init,log_edges; PRIOR |
| sample_deployment(population,prior,text,lengths,frames,rng) | geometry [B,2,6], paths [B,2,F]; PRIOR, calls actual deployment path and spy functions |
| make_conditioner(small_config,parameters=None) | real callable geometry,states,token_count,valid_token_mask -> geometry_tokens,contact_tokens,contact_pad_mask; COND |
| make_cross_attention(small_config,mode,parameters=None) | real callable query,keys,key_padding_mask -> residual output; COND. Inject attention weights via documented semantic roles Q,K,V,out,layer norm (not private keys). |
| sample_mask(lengths,token_count,randomness,mode="native") | selected mask, random replacement mask, mask-token mask; MAR. Exact injected uniforms/priorities and optional phase. |
| cfg_predict(model,sampler,latents,text,pad_mask,selected_mask,geometry,states,cfg,force_mask=False) | predicted/scattered [B,N,C]; MAR. Fake model/sampler record calls. |
| mar_generate(model,sampler,text,lengths,geometry,states,randomness,steps,editable_mask=None,initial=None) | [B,C,N]; MAR. Use actual generation/edit control flow, not a test-only reimplementation. |
| cosine_betas(steps=50) | [steps]; DIFF |
| q_sample(z0,t,eps,betas) | noisy; DIFF |
| posterior_parameters(z0,zt,t,betas) | mean, variance, clipped logvariance; DIFF |
| token_vlb(z0,zt,pred,t,betas) | per token NLL/KL sum across features, NOT timestep-corrected; A |
| reduce_vlb(token_terms,sequence_ids,num_sequences,replicas,num_steps) | scalar and per-sequence values; A, applies timestep correction once. |
| masked_vlb(model,latents,conditions,lengths,mask,t,eps,betas,replicas) | scalar A and optional native MSE diagnostic; A. Explicit injections extend real kernels. |
| ddim_two_call(zt,t,condition,model,betas) | start latent; PROXY. Model callable (z,t,condition) returns clean prediction. |
| full_mask_proxy(model,denoiser,decoder,clean,geometry,states,text,lengths,t,eps,betas) | predicted motion, optional trace of valid indices and calls; PROXY |
| compose(arm,A,B,C,D) | scalar; OBJ; C signed log evidence |
| trainability(arm,selected_names,model,posterior) | actual enabled parameter group mapping; OBJ |
| make_tiny_stack(config,seed) | real small generator/posterior/decoder-interface bundle with controlled weights/no downloads; integration |
| evaluate_tiny_stack(stack,fixture,explicit_randomness,arm) | raw A,B,C,D,total, metric values; integration; model remains unchanged, grads through actual training loss graph |
| checkpoint_load(model,checkpoint,variant,required_metadata) | load result with loaded/missing/unexpected keys or explicit exception; COND/P; synthetic state dict or in-memory bytes |
| parameter_groups(stack,arm,trainable_names,config) | disjoint groups with lr/ownership; OBJ |
| ema_update_value(old,new,decay), warmup_lr(base,step,warmup) | pure policy arithmetic, no actual training; OBJ |

Callbacks in test ABI do not imply production currently has injectable randomness or a small-model factory. Implementation role must add seam(s) without changing normal call defaults, or identify a missing seam and ask for a contract resolution. The interface need not expose every private line; every meaningful branch must be reachable through real call graph. For integration, using mocked neural *predictions* is allowed, mocking the arithmetic or routing under test is not.

Parameter injection should use known semantic operations: identity/nonzero output projections, fixed head biases/means, deterministic supplied tiny weights, explicit log-probability tables and affine denoiser. Never depend on exact internal naming or architecture beyond the specification. Use a separate spy that records values/arguments from actual code; it must not compute or substitute the target response. For a naturally unreachable branch, document it instead of building a fake execution path.

Coordinator will supply a validated facade and run frozen suite; test author may develop against empty stubs and their own independent oracle self-tests. The author does not need any target implementation, checkpoint or repository access.

## Data/evaluation extensions
| API | Contract |
|---|---|
| collate_clips(rows,indices,clip_embeddings,layout_spec) | DATA; packed motion, lengths, clip IDs, side/text alignment; no I/O dependency |
| feature_statistics(rows,valid_lengths) | DATA; train-only supplied rows, masked moments for documented features; output mean,sd |
| select_split_ids(manifest,split,count,seed) | DATA; stable selection and explicit clip identity |
| validate_checkpoint_metadata(metadata,expected,identity) | DATA; channels, stride, side/state order, hashes, required role |
| evaluator_basic(joints,lengths,fps,threshold,fixed_states=None) | EVAL; world speed, valid samples, joint-center penetration counts/rate/max, declared fixed-state measurements |
| paired_metrics(rows_a,rows_b,identity_fields) | EVAL; alignment and individual deltas; no silent missing/duplicate matches |

Actual evaluator routines may currently live in research scripts; facade must call adopted real evaluator or mark the corresponding evaluator-source tests unavailable pending contract approval. Do not fabricate an evaluator for the purpose of passing a blind test. For undefined drift/jitter/cancellation algorithms, request independent specification before creating strict comparisons.
