- Security: defensive hardening of the shell and file-tool floors. On macOS, the Seatbelt profiles around the agent's
  shell and outside agents state more of what they refuse, the boot check measures more of it, and `oara doctor` has
  a new "Mounts over denied folders" row (a warning: expected only if you keep such a folder on its own volume). The
  boot check takes about three seconds longer on a Mac. On every platform, file tools refuse writing your shell
  startup files, git's own configuration and the folders whose contents start at login; on macOS the agent's shell
  refuses them too. Edit those yourself: an installer the agent runs that adds a line to them (`brew shellenv`,
  `rustup`, `nvm`, `conda init`, `git config --global`) now stops with a permission error, so add its line by hand.
  The agent's shell on macOS can no longer change app preferences (`defaults write`); reading them still works.
  With `security.bash_allow_ssh` on, the agent's shell still cannot change `~/.ssh/config`, `rc` or the authorized
  keys (the setting is for using your keys), and cannot read a key that logs in to this Mac's own account (its
  public half is in your `authorized_keys`); give the agent a separate key for remote hosts. Shells the agent runs
  no longer get `SSH_AUTH_SOCK` and cannot reach an ssh or gpg agent (launchd's, 1Password's, Secretive's, gpg's, or
  an `IdentityAgent` your ssh config names), nor ssh on `localhost`; ssh to other hosts still works with a key the shell may read
  (`security.bash_allow_ssh`), not through your ssh agent. The agent's
  shell also cannot move or rename those sockets or the folders above them, so keep an `IdentityAgent` socket
  outside your project folders (an `IdentityAgent` written with `${VAR}` or `%` tokens other than `%d` is not
  recognised). On macOS a
  protected folder that is a link (for example a `~/.ssh` kept in a dotfiles folder) is now protected at its target
  too. A checkpoint restore no longer writes your startup files back.
