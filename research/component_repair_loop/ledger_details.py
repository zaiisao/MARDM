"""Attach repair provenance to the chronological decision ledger."""
from common import *
DETAILS={
 'geometry_mean_v1':('Prior mean mismatch','geometry.py and repairs/geometry_mean.py','geometry_fit','geometry_development','geometry_confirmation_A','Scoped posterior consistency only. Integration was subsequently rejected.'),
 'bilateral_prior_v1':('Missing simultaneous bilateral interaction','contact_prior.py','contact_fit','contact_development',None,'No improvement over the independently calibrated control.'),
 'binary_temperature_v1':('Possible overconcentration of loading posterior','sensor_calibration.py','sensor_fit','sensor_development',None,'F1 and Brier worsened on S7. No seven-state labels were used.'),
 'aligned_reorder_v1':('Duplicate foot keys and misaligned neighborhoods under optional reordering','models/MARDM.py and models/contact_conditioning.py',None,'diagnostics/test_contact_reorder.py',None,'Scoped synthetic permutation and native valid-query parity passed.'),
 'geometry_covariance_v2':('Residual prior covariance mismatch','geometry_covariance.py','geometry_cov_fit','geometry_cov_development',None,'Coverage improved while physical log-partition and invalid fraction deteriorated.'),
 'geometry_mean_integration':('Native effects of the mean correction','geometry_downstream.py',None,'geometry_downstream_development',None,'Penetration upper confidence bound exceeded the 0.01 m margin.'),
 'cross_lag_prior_v1':('Missing previous opposite-foot state','contact_lag.py','contact_lag_fit','contact_lag_development',None,'No improvement over independent calibration or alternation control.'),
 'context_adapter_v1':('Generated visible-context mismatch','generator.py','generator_fit','generator_development',None,'Masked hybrid MSE improved slightly. Native timing and sticking failed.'),
 'context_adapter_native_regression':('Recorded-caption regression for context adapter','generator_regression.py','generator_fit','generator_regression_development',None,'Sticking and episode displacement worsened on development. Historical panel also worsened.'),
 'retimed_adapter_v2':('Timing variations correlated with visible context','retimed.py','retimed_fit','retimed_development',None,'Native timing and swing screens failed.'),
 'relative_phase_prior_v1':('No per-sequence length input in prior','contact_phase.py','contact_phase_fit','contact_phase_development',None,'No score or phase-occupancy gain over constant calibration.'),
 'paired_local_v3':('Visible context confounds timing interventions','paired_local.py','paired_local_fit','paired_local_development',None,'Identical visible context did not establish native timing or event improvement.'),
 'contrast_adapter_v4':('Weak differential gradient under paired native MSE','contrast_fit.py','contrast_fit','contrast_diagnostic_development',None,'Train-calibrated contrast weighting failed held-out difference MSE and gain gates.'),
 'shared_noise_adapter_v5':('Individually noised targets confound a same-input plan contrast','shared_noise_fit.py','shared_noise_fit','shared_noise_diagnostic_development','shared_noise_development','Paired target improved, but native timing, event error and text confidence failed. No promotion.'),
}
def main():
 p=HERE/'repair_ledger.json';v=read(p)
 for item in v:
  target,code,fit,dev,confirm,why=DETAILS[item['repair']]
  if item['evidence'].startswith('/'):item['evidence']='results/'+Path(item['evidence']).name
  item.update(target=target,implementation=code,starting_point='Frozen P0/P3 and original AE unless noted in protocol',
   fit_manifest=f'manifests/fits.json#{fit}' if fit else None,
   development=dev if dev.endswith('.py') else f'results/{dev}.json',
   confirmation=f'results/{confirm}.json' if confirm else None,decision_reason=why,
   configuration='protocol.json',rollback='Original integrated P0/P3 retained')
 dump(p,v)
if __name__=='__main__':main()
