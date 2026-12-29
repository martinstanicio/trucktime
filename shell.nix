{
  pkgs ? import <nixpkgs> { },
}:
pkgs.mkShell {
  packages = with pkgs; [
    python314
    unixodbc
    uv
    (pkgs.writeShellScriptBin "colab" ''
      exec ${pkgs.uv}/bin/uvx --with keyrings.alt --from google-colab-cli colab "$@"
    '')
  ];

  env = {
    LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (
      with pkgs;
      [
        glib
        stdenv.cc.cc.lib
        unixodbc
        zlib
      ]
    );
    UV_PYTHON = "${pkgs.python314}/bin/python";
  };

  shellHook = ''
    if [ -d .venv ]; then
      source .venv/bin/activate
    else
      echo "No .venv found. Run 'uv sync' to create it and install dependencies."
    fi
  '';
}
