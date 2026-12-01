FROM node:22.19-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates \
       git \
       python3 \
       python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN npm install -g --ignore-scripts --no-audit --no-fund \
    @earendil-works/pi-coding-agent@1.5.2

WORKDIR /opt/trailrig
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY examples ./examples
RUN python3 -m pip install --no-build-isolation --no-deps --break-system-packages . \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

RUN useradd --create-home --uid 10001 trailrig
USER trailrig

WORKDIR /workspace
CMD ["pi", "--version"]

