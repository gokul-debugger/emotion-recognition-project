# Security

This is a small research and demo project, not a hosted service.

- The dashboard binds to `127.0.0.1` only, switches Streamlit usage statistics off, and neither saves nor sends frames.
  It is meant for local use. Do not expose it to a network.
- Model files are downloaded from the EmotiEffLib project by that library on first use. The YuNet detector is fetched by you
  from OpenCV Zoo. Check the source and hash of anything you download.

To report a vulnerability, use GitHub's private vulnerability reporting for this repository (Security tab) if it is enabled.
Otherwise open an issue that describes the problem without sensitive details, and ask for a private channel.
