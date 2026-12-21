# Do not edit, generated automatically by <tools/update-nix-wheels>.
#
# One internally consistent resolution per python version, produced by
# `uv pip compile --index-url https://michael-denyer.github.io/numpy-mkl --python <interpreter>
#  --python-version <version> --python-platform x86_64-manylinux_2_28`, where keys like
# "3.15" resolve with the default build (3.15+gil) and keys like "3.15t" with
# the free-threaded one, which nix/lib.nix selects for pythonXYZFreeThreading.
{
  "3.12" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/10/19/ff68ffe779e5f9d0431e20cf016c15e2bed0b67c9adc3d76329a75d4656e/intel_cmplr_lib_ur-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-cfJI5uFjb13hQOWiyj/7idVUJpo5afL4si1oGax9LPY=";
    };
    "intel-openmp" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/ef/bd/d1e8fad6999a1f281f6034565d43a8d5e1472635ce35e53e300fc4cac86b/intel_openmp-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-1lkt7pIZCboTuuSgoL/Ya81M+W11ZwqUqS5ZhABIfkU=";
    };
    "mkl" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/9b/bf/383e5de35435bf44813fe71b9b094f344752c99af456b5a65712e0f4f5f7/mkl-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-is58D+FoHW7dXojK7JfOpSzFc6gu2/7+tu8mO7TogDQ=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/mkl_service-2.9.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-XfpERRj85jSbpaqKXGTmGpvzrbDV2OUdxB54Fcpr2/c=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-cT5mnZh2cLfN/K2kMxT7O6wtxN9OcMWpQgC8kTWqVDw=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-hGA6mbw+3aAvaIIhIYG6VDKKm6FVUfCG2HhLDLuT1Ak=";
    };
    "tbb" = {
      version = "2023.3.0";
      url = "https://files.pythonhosted.org/packages/c6/b8/e0bdb87b49975cb183c74a81b3967df3c88a49a2669541c06d6e4b0973d7/tbb-2023.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-rYhKi3svfcyA+/yZW41Ud4pzsaLL59z56GciTM/qJe0=";
    };
    "tcmlib" = {
      version = "1.7.0";
      url = "https://files.pythonhosted.org/packages/84/5e/c04170b254b1a963c39aa8b084c28fac2d6975fc6dd7a4e3253f2aa3d0d6/tcmlib-1.7.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-5pfbg+auqJhU3bEo+Tg07OsDQVNYw/9/3nxHktrcJdU=";
    };
    "umf" = {
      version = "1.3.0";
      url = "https://files.pythonhosted.org/packages/af/ea/83fe94beb0fa9f1f53ee279a4584408f9fb3569568de72579817106ab171/umf-1.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-JUKJWfT+kinRlR4kgfRng0sOydfWrKWev4uY9LCt+D8=";
    };
  };
  "3.13" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/10/19/ff68ffe779e5f9d0431e20cf016c15e2bed0b67c9adc3d76329a75d4656e/intel_cmplr_lib_ur-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-cfJI5uFjb13hQOWiyj/7idVUJpo5afL4si1oGax9LPY=";
    };
    "intel-openmp" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/ef/bd/d1e8fad6999a1f281f6034565d43a8d5e1472635ce35e53e300fc4cac86b/intel_openmp-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-1lkt7pIZCboTuuSgoL/Ya81M+W11ZwqUqS5ZhABIfkU=";
    };
    "mkl" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/9b/bf/383e5de35435bf44813fe71b9b094f344752c99af456b5a65712e0f4f5f7/mkl-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-is58D+FoHW7dXojK7JfOpSzFc6gu2/7+tu8mO7TogDQ=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/mkl_service-2.9.0-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-HWeFDLXnscG4jTtqRfpcrw40l9ne4CxR4zwri/0ZTnU=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/numpy-2.5.5-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-Ywm7laC1JTvWtoygDH8AxrIVJNxPqUqHdO+rqKS9PIQ=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/scipy-1.18.1-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-GSTPrG9W3AjzcRFkcgmLqSy3nx2ApVm87Ud+JKjmxrQ=";
    };
    "tbb" = {
      version = "2023.3.0";
      url = "https://files.pythonhosted.org/packages/c6/b8/e0bdb87b49975cb183c74a81b3967df3c88a49a2669541c06d6e4b0973d7/tbb-2023.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-rYhKi3svfcyA+/yZW41Ud4pzsaLL59z56GciTM/qJe0=";
    };
    "tcmlib" = {
      version = "1.7.0";
      url = "https://files.pythonhosted.org/packages/84/5e/c04170b254b1a963c39aa8b084c28fac2d6975fc6dd7a4e3253f2aa3d0d6/tcmlib-1.7.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-5pfbg+auqJhU3bEo+Tg07OsDQVNYw/9/3nxHktrcJdU=";
    };
    "umf" = {
      version = "1.3.0";
      url = "https://files.pythonhosted.org/packages/af/ea/83fe94beb0fa9f1f53ee279a4584408f9fb3569568de72579817106ab171/umf-1.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-JUKJWfT+kinRlR4kgfRng0sOydfWrKWev4uY9LCt+D8=";
    };
  };
  "3.14" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/10/19/ff68ffe779e5f9d0431e20cf016c15e2bed0b67c9adc3d76329a75d4656e/intel_cmplr_lib_ur-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-cfJI5uFjb13hQOWiyj/7idVUJpo5afL4si1oGax9LPY=";
    };
    "intel-openmp" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/ef/bd/d1e8fad6999a1f281f6034565d43a8d5e1472635ce35e53e300fc4cac86b/intel_openmp-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-1lkt7pIZCboTuuSgoL/Ya81M+W11ZwqUqS5ZhABIfkU=";
    };
    "mkl" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/9b/bf/383e5de35435bf44813fe71b9b094f344752c99af456b5a65712e0f4f5f7/mkl-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-is58D+FoHW7dXojK7JfOpSzFc6gu2/7+tu8mO7TogDQ=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/mkl_service-2.9.0-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-+385G1FJ12J+gblu7rLutJY/CjGLNjES/7g8+yizRRs=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/numpy-2.5.5-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-DEYLXxWz/Yt2z5kyOJggxv1bQLRxfLrfWAMisubeLWQ=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/scipy-1.18.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-urSOSBSrgEZdecKpRRBUCxaFQMvin5jEwPKStTFVYx8=";
    };
    "tbb" = {
      version = "2023.3.0";
      url = "https://files.pythonhosted.org/packages/c6/b8/e0bdb87b49975cb183c74a81b3967df3c88a49a2669541c06d6e4b0973d7/tbb-2023.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-rYhKi3svfcyA+/yZW41Ud4pzsaLL59z56GciTM/qJe0=";
    };
    "tcmlib" = {
      version = "1.7.0";
      url = "https://files.pythonhosted.org/packages/84/5e/c04170b254b1a963c39aa8b084c28fac2d6975fc6dd7a4e3253f2aa3d0d6/tcmlib-1.7.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-5pfbg+auqJhU3bEo+Tg07OsDQVNYw/9/3nxHktrcJdU=";
    };
    "umf" = {
      version = "1.3.0";
      url = "https://files.pythonhosted.org/packages/af/ea/83fe94beb0fa9f1f53ee279a4584408f9fb3569568de72579817106ab171/umf-1.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-JUKJWfT+kinRlR4kgfRng0sOydfWrKWev4uY9LCt+D8=";
    };
  };
  "3.15" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/10/19/ff68ffe779e5f9d0431e20cf016c15e2bed0b67c9adc3d76329a75d4656e/intel_cmplr_lib_ur-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-cfJI5uFjb13hQOWiyj/7idVUJpo5afL4si1oGax9LPY=";
    };
    "intel-openmp" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/ef/bd/d1e8fad6999a1f281f6034565d43a8d5e1472635ce35e53e300fc4cac86b/intel_openmp-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-1lkt7pIZCboTuuSgoL/Ya81M+W11ZwqUqS5ZhABIfkU=";
    };
    "mkl" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/9b/bf/383e5de35435bf44813fe71b9b094f344752c99af456b5a65712e0f4f5f7/mkl-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-is58D+FoHW7dXojK7JfOpSzFc6gu2/7+tu8mO7TogDQ=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/mkl_service-2.9.0-cp315-cp315-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-KYnDVWnA1mK5qWWHPbjNP4PwCCdKSTXyA5drOUyJhvE=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/numpy-2.5.5-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-n0U5azagH0Y0X3JcHtMeQlKhx+W4D7QlBcvFZetCtYE=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/scipy-1.18.1-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-ZIYVykXEfF1fDiyzzxeESKD0QlJySaHNrMBPi1sX024=";
    };
    "tbb" = {
      version = "2023.3.0";
      url = "https://files.pythonhosted.org/packages/c6/b8/e0bdb87b49975cb183c74a81b3967df3c88a49a2669541c06d6e4b0973d7/tbb-2023.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-rYhKi3svfcyA+/yZW41Ud4pzsaLL59z56GciTM/qJe0=";
    };
    "tcmlib" = {
      version = "1.7.0";
      url = "https://files.pythonhosted.org/packages/84/5e/c04170b254b1a963c39aa8b084c28fac2d6975fc6dd7a4e3253f2aa3d0d6/tcmlib-1.7.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-5pfbg+auqJhU3bEo+Tg07OsDQVNYw/9/3nxHktrcJdU=";
    };
    "umf" = {
      version = "1.3.0";
      url = "https://files.pythonhosted.org/packages/af/ea/83fe94beb0fa9f1f53ee279a4584408f9fb3569568de72579817106ab171/umf-1.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-JUKJWfT+kinRlR4kgfRng0sOydfWrKWev4uY9LCt+D8=";
    };
  };
  "3.15t" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/10/19/ff68ffe779e5f9d0431e20cf016c15e2bed0b67c9adc3d76329a75d4656e/intel_cmplr_lib_ur-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-cfJI5uFjb13hQOWiyj/7idVUJpo5afL4si1oGax9LPY=";
    };
    "intel-openmp" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/ef/bd/d1e8fad6999a1f281f6034565d43a8d5e1472635ce35e53e300fc4cac86b/intel_openmp-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-1lkt7pIZCboTuuSgoL/Ya81M+W11ZwqUqS5ZhABIfkU=";
    };
    "mkl" = {
      version = "2026.3.0";
      url = "https://files.pythonhosted.org/packages/9b/bf/383e5de35435bf44813fe71b9b094f344752c99af456b5a65712e0f4f5f7/mkl-2026.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-is58D+FoHW7dXojK7JfOpSzFc6gu2/7+tu8mO7TogDQ=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/mkl_service-2.9.0-cp315-cp315t-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-ABISFxdLAbYYuGA7vpFsbwLOplp8BNKEMBYdeUxKPGk=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/numpy-2.5.5-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-WlYG8Zl58NnUBVNUAcyAnJIeyvpyCvlCJKb8bbApS18=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.28/scipy-1.18.1-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-PAs+4Bg8/v84JqKboldTJmFItaLxHfKTzPDDZNoORNQ=";
    };
    "tbb" = {
      version = "2023.3.0";
      url = "https://files.pythonhosted.org/packages/c6/b8/e0bdb87b49975cb183c74a81b3967df3c88a49a2669541c06d6e4b0973d7/tbb-2023.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-rYhKi3svfcyA+/yZW41Ud4pzsaLL59z56GciTM/qJe0=";
    };
    "tcmlib" = {
      version = "1.7.0";
      url = "https://files.pythonhosted.org/packages/84/5e/c04170b254b1a963c39aa8b084c28fac2d6975fc6dd7a4e3253f2aa3d0d6/tcmlib-1.7.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-5pfbg+auqJhU3bEo+Tg07OsDQVNYw/9/3nxHktrcJdU=";
    };
    "umf" = {
      version = "1.3.0";
      url = "https://files.pythonhosted.org/packages/af/ea/83fe94beb0fa9f1f53ee279a4584408f9fb3569568de72579817106ab171/umf-1.3.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-JUKJWfT+kinRlR4kgfRng0sOydfWrKWev4uY9LCt+D8=";
    };
  };
}
