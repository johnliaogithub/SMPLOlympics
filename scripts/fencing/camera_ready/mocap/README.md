# Mocap evaluation (camera-ready)
- `mocap_check.py`, `mocap_pair_video.py`: what is in `sample_data/fencing_all.pkl` (2-fencer bouts + bystander) and a stick-figure video.
- `amp_eval.py`: AMP-style discriminator + k-NN precision/recall in joint space. `AMP_REF=raw` (mocap) or `tracked` (PULSE-tracked).
- `latent_eval.py`: comparison in PULSE latent space (Frechet, k-NN, classifier) against PULSE-tracked mocap.
- Policy motion: `phc/paper/eval_h2h.py +env.h2h_dump=<file>` (body rotations, roots, decoder latents of both agents).
- Tracked mocap: upstream PULSE (github.com/ZhengyiLuo/PULSE @ 1665985) cloned to /pub0/johnliao/ext_eval/PULSE with
  `pulse_clone.patch` (recorder in im_amp_players.py; fencing humanoid loading + 25-shape collision filter ported from
  SMPLOlympics), our `pulse_vae_iclr/Humanoid.pth` copied in, sample_data + data/smpl symlinked. Command:
  PULSE_DUMP=<out.pt> python phc/run_hydra.py env.task=HumanoidImDistillGetup env=env_im_vae learning=im_z_fit
    env.motion_file=sample_data/fencing_all.pkl test=True im_eval=True env.num_envs=38 headless=True epoch=-1
    no_virtual_display=True exp_name=pulse_vae_iclr robot=smpl_humanoid_fencing robot.has_dof_subset=True
