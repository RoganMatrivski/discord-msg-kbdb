FROM rust:1.96-slim-trixie AS builder
RUN apt-get update && apt-get install -y \
    pkg-config libssl-dev cmake git protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /usr/src/app

# 1. Copy only manifests first
COPY Cargo.toml Cargo.lock ./
COPY lib/discord/Cargo.toml lib/discord/Cargo.toml
COPY lib/discord/Cargo.lock lib/discord/Cargo.lock

# 2. Stub out all sources
RUN mkdir -p src lib/discord/src \
    && echo "fn main() {}" > src/main.rs \
    && echo "pub fn _dummy() {}" > lib/discord/src/lib.rs \
    && cargo build --release \
    && rm -rf src lib/discord/src

# 3. Now copy real source and touch main.rs so cargo knows to relink
COPY src ./src
COPY lib/discord/src ./lib/discord/src

RUN apt-get update && apt-get install -y \
    g++ \
    && rm -rf /var/lib/apt/lists/*

RUN touch src/main.rs lib/discord/src/lib.rs \
    && cargo build --release

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y ca-certificates libssl3 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /usr/src/app/target/release/discord-msg-kb .
ENV XDG_CACHE_HOME=/data/cache
VOLUME /data
ENTRYPOINT ["./discord-msg-kb"]
