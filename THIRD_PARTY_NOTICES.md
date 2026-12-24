# Third-party notices and provenance

Goal-Zero is a modified version of TD-JEPA and Meta Motivo. Original Goal-Zero
contributions and modifications are licensed under CC BY-NC 4.0 unless otherwise
stated. Copyright remains with the respective rights holders.
Existing upstream notices are retained; a Meta notice does not attribute later
Goal-Zero contributions to Meta.

The MIT notices below apply to upstream material incorporated or adapted from
the named projects. They do not relicense other material in the same files.
The repository's main license does not remove the MIT permissions for upstream
MIT material. No affiliation with or endorsement by upstream authors is implied.

## TD-JEPA and Meta Motivo

- Sources: https://github.com/facebookresearch/td_jepa and
  https://github.com/facebookresearch/metamotivo.
- Copyright: Meta Platforms, Inc. and affiliates, as stated in inherited files.
- License: CC BY-NC 4.0; full text in [LICENSE](LICENSE).
- Scope: inherited material throughout `metamotivo/`, data-processing scripts,
  and other files carrying upstream notices.
- Changes: Goal-Zero planning and reward adaptation; additional backbones and
  evaluations; custom reward tasks; replay loading and sampling changes;
  exploration; experiment orchestration; and reporting. These are modifications
  by Goal-Zero contributors, not upstream releases.

### Review of Meta file notices

Meta notices remain on inherited files and on CRL/MQE
agents and model wrappers that reuse the repository's agent, network, or
checkpoint structure. The Goal-Zero evaluator follows the inherited evaluation
structure and retains its notice with an explicit modification statement.

The files `metamotivo/agents/crl/nn_models.py`,
`metamotivo/agents/mqe/nn_models.py`, and `metamotivo/envs/maze_custom.py`
carry upstream OGBench/MQE notices recorded
below. Importing Meta utilities does not itself attribute these files to Meta.

## OGBench and MQE

- OGBench: https://github.com/seohongpark/ogbench, source revision
  `1d4140997f60c52c6fb0702ec100dc988b18c548` referenced in
  `metamotivo/agents/crl/nn_models.py`.
- MQE: https://github.com/WJ2003B/mqe-release, source revision
  `04c2697405233e4313fab43e05bd4d95f1b3e111` referenced in
  `metamotivo/agents/mqe/nn_models.py`.
- Scope: upstream-derived portions of `metamotivo/agents/crl/{agent,model,nn_models}.py`
  and `metamotivo/agents/mqe/{agent,model,nn_models}.py`, and the `MAZE_MAPS`
  layouts in `metamotivo/envs/maze_custom.py` from OGBench's
  `ogbench/locomaze/maze.py`.
- Changes: PyTorch implementations integrated with this repository's network,
  replay, training, checkpoint, and Goal-Zero distance interfaces.
- The two referenced revisions contain the same MIT notice, reproduced below.
  The MQE source's copyright attribution is preserved exactly as supplied.

```text
The MIT License (MIT)

Copyright (c) 2024 OGBench Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## GAS

- Source: https://github.com/qortmdgh4141/GAS.
- Reference revision: `c9e590fcd6f082de677d332a84e44a1a631da5c5`, recorded by
  the GAS reference fixtures in `tests/fixtures/`.
- Scope: upstream-derived portions of `metamotivo/agents/gas/{agent,dataset,graph,goal_conditioned,model}.py`.
- Changes: PyTorch port; repository replay and checkpoint integration;
  Goal-Zero distance interface; caching; and replay-supported graph options.
- Copyright: 2025 Seungho Baek.
- License: MIT; full notice reproduced below.

```text
MIT License

Copyright (c) 2025 Seungho Baek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Switching Successor Measures / FB pi-Switch

- Source: https://github.com/stestoKTH/switching-successor-measures.
- Scope: reference-derived portions of `metamotivo/agents/fb_pi_switch/agent.py`
  and `metamotivo/agents/fb_pi_switch/model.py`.
- Changes: PyTorch implementation with repository networks, replay sampling,
  two-stage training, and checkpoint handling.
- License text verified at revision `23c62fb7eb3ec021c3efba117ed01934f98f2e27`.
  The original implementation did not record the reference code revision;
  this identifies the verified license revision, not a verified port revision.

```text
MIT License

Copyright (c) 2026 Stefan Stojanovic

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Provenance still to verify

- Confirm the original FB pi-Switch reference revision and the exact boundary
  between independently implemented and adapted CRL / FB pi-Switch material.
  Their notices are retained conservatively pending that review.
- Confirm rights holders for original contributions under any applicable
  employment or institutional agreements. Git authorship alone does not
  establish ownership; existing notices have not been reassigned.

## DrQ-v2

- Source: https://github.com/facebookresearch/drqv2.
- License reference revision: `c0c650b76c6e5d22a7eb5f2edffd1440fe94f8ef`.
  The inherited source linked to `main` without recording a port revision.
- Scope: DrQ-v2-derived network components in `metamotivo/nn_models.py`,
  including the `DrQEncoder` convolutional trunk explicitly credited there.
- Changes: integration with repository architecture configuration and encoder
  interfaces. Other material in this file retains its existing terms.

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Installed dependencies retain their own licenses. These notices cover material
included in this repository, not a redistribution of the dependency environment.
