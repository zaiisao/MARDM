"""Append scoped findings while preserving all existing issue IDs and criteria."""
from common import *
def main():
 f=ROOT/'ISSUE_REGISTER.md';s=f.read_text();start='<!-- component-repair-loop:start -->';end='<!-- component-repair-loop:end -->'
 section="""<!-- component-repair-loop:start -->
## Component repair loop — scoped evidence

Existing issue IDs and closure criteria remain unchanged. See [repair report](research/component_repair_loop/REPORT.md) for effect sizes, uncertainty and promotion decisions.

| Issues | Evidence and disposition |
|---|---|
| CC-01–04 | Context, global retiming, paired-local and shared-noise candidates require native timing and laterality validation. The optional hard-reorder key and position defect was fixed under its own synthetic contract. No native conditioning closure. |
| CP-01–03 | Joint, lagged and relative-phase prior candidates did not pass development. Binary temperature worsened F1 and Brier on S7. Ground reference and seven-state truth remain unresolved. |
| PE-01–04 | Native sticking and event behavior remain unvalidated for promotion. Geometry mean correction improved posterior consistency but failed the integrated penetration screen. No physical gate closure. |
| LO-04, LO-06–07 | Paired gradient allocation and shared-input controls identify a limited conditional training signal. No claim of a fundamental objective incompatibility. |
| MR-01, MR-04 | The native AE and root–foot cancellation remain separate from geometry-prior consistency. No AE changes. |
| TE-01, TE-04, TE-06 | Teacher-forced contrast improvements do not establish native execution. Fixed supplied plans and independent held-out checks remain required. Optional reorder tests preserve native valid-query parity. |

The original P0/P3 configuration remains the integrated baseline. The geometry mean adapter is accepted only for prior/posterior consistency. The optional reorder fix is scoped to hard pseudo reordering.
<!-- component-repair-loop:end -->"""
 if start in s:
  a=s.index(start);b=s.index(end,a)+len(end);s=s[:a]+section+s[b:]
 else:s=s.rstrip()+'\n\n'+section+'\n'
 f.write_text(s)
if __name__=='__main__':main()
