"""Native generation evaluation using the existing matched evaluator."""
from research.physical_likelihood_continuation.common import STORE,OUT
from research.full_dataset_contact_diffusion_recovery import evaluate as ev
ev.STORE=STORE
ev.OUT=OUT
if __name__=='__main__':ev.main()
