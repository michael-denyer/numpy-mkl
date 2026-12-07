# Do not edit, generated automatically by <tools/update-nix-wheels>.
#
# One internally consistent resolution per python version, produced by
# `uv pip compile --index-url https://michael-denyer.github.io/numpy-mkl --python <interpreter>
#  --python-version <version> --python-platform x86_64-manylinux_2_28`, where keys like
# "3.15" resolve with the default build (3.15+gil) and keys like "3.15t" with
# the free-threaded one, which nix/lib.nix selects for pythonXYZFreeThreading.
{
  "3.12" = {
    intel-cmplr-lib-ur = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    intel-openmp = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    mkl = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    mkl-service = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/mkl_service-2.9.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-H11sFrW79CZ5fZJkrHqzslnpFl4M6mj0yerTJ0j28xw=";
    };
    numpy = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-Q8gCfqxZ7IEIY0WdmA/pHpT4w3H898x5CA/c7c0E/4I=";
    };
    scipy = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-Os6ETwuk7uFwxy0toFUYoD65a/c0c8QS6GEL1eBFiLY=";
    };
    tbb = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    tcmlib = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    umf = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.13" = {
    intel-cmplr-lib-ur = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    intel-openmp = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    mkl = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    mkl-service = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/mkl_service-2.9.0-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-b65HYxfGd2OCn+CuM+kV2twtYoAE1mvBH22qPSamvfM=";
    };
    numpy = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/numpy-2.5.5-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-sI4/vO1xg9j+loV4oVAknEQeeTXS7TyNJlyjIpDW3pM=";
    };
    scipy = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/scipy-1.18.1-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-T03tqwMUmM636zzipAlmb8/kV1E+n8e/CX2qxkfZE6c=";
    };
    tbb = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    tcmlib = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    umf = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.14" = {
    intel-cmplr-lib-ur = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    intel-openmp = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    mkl = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    mkl-service = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/mkl_service-2.9.0-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-X0wKrDkyALS6Dl95es5cTJK9+++usc1p+3O6oYPqmUs=";
    };
    numpy = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/numpy-2.5.5-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-x5qWpRZCaopsVJi4t5ghNJf6mnRHd8Vdp5ggOEgdBuU=";
    };
    scipy = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/scipy-1.18.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-YEEPLiR/n7xoLG2IXVPzbs+96mOW84dHLnBknpN6GwY=";
    };
    tbb = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    tcmlib = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    umf = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.15" = {
    intel-cmplr-lib-ur = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    intel-openmp = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    mkl = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    mkl-service = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/mkl_service-2.9.0-cp315-cp315-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-dkYpyo2haqLFY8agpt8TaGmHEgnZtQty0baUD+dVGz0=";
    };
    numpy = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/numpy-2.5.5-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-kdZuqnmlMjC/bh9hb4uFaFt0fbfCMkShdoS4f/3Fkns=";
    };
    scipy = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/scipy-1.18.1-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-ikNwcj/7Nb4YMgcaM+pmYgfOWOXOwr5vltTVL1oaOt4=";
    };
    tbb = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    tcmlib = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    umf = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.15t" = {
    intel-cmplr-lib-ur = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    intel-openmp = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    mkl = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    mkl-service = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/mkl_service-2.9.0-cp315-cp315t-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-K+TeyZvHuTDkHHWPPdM9di4XcgVTXNEUaf2SeF+oUho=";
    };
    numpy = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/numpy-2.5.5-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-fRahWQ7S8sHKAMDw0v7kblkS3twHvSuRiNjemO7rwIg=";
    };
    scipy = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.26/scipy-1.18.1-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-BjWkg1J7NTMYX9tsXZJDaq4w7b3awhowF7u2wQRhmaw=";
    };
    tbb = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    tcmlib = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    umf = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
}
