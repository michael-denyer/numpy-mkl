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
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    "intel-openmp" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    "mkl" = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/mkl_service-2.9.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-h1+3Hmg81BX1rL2umHkcq9h0+Ry5ZV0vtv7Ezd6EE4w=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-ZStUsAIHicGu8sVYGp2TJrTMXMqo+QOXwp3ooFWiTUo=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-mr+dLL1OytNmO0rmDJ5BC8tBjHbtQ6b6huciYo5F6NY=";
    };
    "tbb" = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    "tcmlib" = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    "umf" = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.13" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    "intel-openmp" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    "mkl" = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/mkl_service-2.9.0-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-qwBK5Xajc/5X5NCnvbZVP83Zwrnt/VmRveusmrwPWxo=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/numpy-2.5.5-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-iaZvLvpu0GZevXZRv0oL/NbyvYUdiUOv9bWIFtZ5r34=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/scipy-1.18.1-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-Cce/5kPbhJdfF2D0Y2WfNGhB3kFVKzmZhkmFS2GlsAg=";
    };
    "tbb" = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    "tcmlib" = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    "umf" = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.14" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    "intel-openmp" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    "mkl" = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/mkl_service-2.9.0-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-0sqw2s3hA+2oZCxCQdexNLh3KN69LoRSH8e9J0OocFo=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/numpy-2.5.5-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-raftjTnBjXeLU0oCo3a8gicH8VkA3CeFrGamQYA25T4=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/scipy-1.18.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-4JYrJSbioFtsJrt8yzWvPeE10cKPIpPJi2eY3UZwo7I=";
    };
    "tbb" = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    "tcmlib" = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    "umf" = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.15" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    "intel-openmp" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    "mkl" = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/mkl_service-2.9.0-cp315-cp315-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-uCYKyC6o+PtN7xhDDLy+azlvpfcO67ROeOicqZ4acxg=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/numpy-2.5.5-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-f7QR4hSHJ1QpCQ7TAA+LgoHOZfgsoHuPxsXKPHOSdx0=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/scipy-1.18.1-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-YiDogEnfepbyskiy0jsdu73OM1VsMV0eSowanzD3kYQ=";
    };
    "tbb" = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    "tcmlib" = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    "umf" = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
  "3.15t" = {
    "intel-cmplr-lib-ur" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/d3/9c/796be24918e09a1318cb8a09b54130e7f0fe602054ec43e7d71bafa812c8/intel_cmplr_lib_ur-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-W0Vp7Mx0G8nMurlaaN8WyYX3QDS9rEal4dyrzAy7v6U=";
    };
    "intel-openmp" = {
      version = "2026.2.1";
      url = "https://files.pythonhosted.org/packages/15/1d/d35b51b466e85d21c4e92f5e0cbbebe81450779bd6d3e0d6e3ae78b1c3aa/intel_openmp-2026.2.1-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-PV/zf3f8ZQC/LxXWbw18Ci3UvaJtVjlurYD3FAs7v38=";
    };
    "mkl" = {
      version = "2026.2.2";
      url = "https://files.pythonhosted.org/packages/79/bb/558b5279eaf1e830371d061c52dc81ed21fd15e15cb3bde14db00d8e7477/mkl-2026.2.2-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-2mpNIpISvRCJKf6rkX4lC77XATILhP3sR2duMTxOYVI=";
    };
    "mkl-service" = {
      version = "2.9.0";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/mkl_service-2.9.0-cp315-cp315t-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-XjgASaSkmPgT3CVX3gyP7gyG3z0ivIhf+Ua6xdq9nCQ=";
    };
    "numpy" = {
      version = "2.5.5";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/numpy-2.5.5-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-XDtxJibckzxcpvDx+QNobuK/6OOY95bt6sAJU0YBowE=";
    };
    "scipy" = {
      version = "1.18.1";
      url = "https://github.com/michael-denyer/numpy-mkl/releases/download/0.3.27/scipy-1.18.1-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      hash = "sha256-IVcDgFDok2vWe69EqOz5rEt69EptJYyRIvmjxRNOupg=";
    };
    "tbb" = {
      version = "2023.2.0";
      url = "https://files.pythonhosted.org/packages/59/fd/8ca476c7b2513b1e64e08d3f5404c8ed19b34d0213000b5e23b3a91676c2/tbb-2023.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-fYBhW26XDxFnH6BbbqqUg6yGT7/lJawoAnGnizeHC3w=";
    };
    "tcmlib" = {
      version = "1.6.0";
      url = "https://files.pythonhosted.org/packages/a4/95/d2616129c971d989c1f5ec2ea697a6885165570c69d9fa50bfbde8195d26/tcmlib-1.6.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-RsJJGYi/0YxHM+6wispqOGcGpJe5LMUdFV833eoAPBQ=";
    };
    "umf" = {
      version = "1.2.0";
      url = "https://files.pythonhosted.org/packages/e9/98/4df9fdfac2af58f63652936c6f90c4dbf7c237f6aed2c4310c9583e177b0/umf-1.2.0-py2.py3-none-manylinux_2_28_x86_64.whl";
      hash = "sha256-I40Yb92enA/hSJ2pWxmwt5BF/ibEqpi9CgIqKjYDwZU=";
    };
  };
}
