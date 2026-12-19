# Third-party notices

The embodied AI workloads are released under the MIT License (see [LICENSE](LICENSE)). They include material from the projects below, each under its own license. Their copyright and permission notices follow, as those licenses require.

## llama.cpp and ggml

<https://github.com/ggml-org/llama.cpp>, MIT License.

| here | llama.cpp / ggml source |
|---|---|
| `models/kquants.py` | `quantize_row_q4_K_ref`, `quantize_row_q6_K_ref`, `make_qkx2_quants`, `make_qx_quants` and `nearest_int` (`ggml/src/ggml-quants.c`), ported to numpy |

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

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
