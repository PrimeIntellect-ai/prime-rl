//! Request and response bodies: streamed through from a peer, or buffered.

use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use http_body_util::Full;
use hyper::body::{Body, Frame, Incoming, SizeHint};

use crate::policy::Lease;
use crate::upstream::UpstreamBody;

pub enum ReqBody {
    Stream(Incoming),
    Full(Full<Bytes>),
}

impl Body for ReqBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        match self.get_mut() {
            ReqBody::Stream(body) => Pin::new(body).poll_frame(cx),
            ReqBody::Full(body) => Pin::new(body)
                .poll_frame(cx)
                .map_err(|never| match never {}),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            ReqBody::Stream(body) => body.is_end_stream(),
            ReqBody::Full(body) => body.is_end_stream(),
        }
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            ReqBody::Stream(body) => body.size_hint(),
            ReqBody::Full(body) => body.size_hint(),
        }
    }
}

/// A response body. An upstream body holds the lease on its worker until the
/// client has read it to the end or gone away.
pub enum RespBody {
    Upstream {
        body: Box<UpstreamBody>,
        _lease: Lease,
    },
    Full(Full<Bytes>),
}

impl RespBody {
    pub fn full(bytes: impl Into<Bytes>) -> Self {
        RespBody::Full(Full::new(bytes.into()))
    }
}

impl Body for RespBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        match self.get_mut() {
            RespBody::Upstream { body, .. } => Pin::new(body).poll_frame(cx),
            RespBody::Full(body) => Pin::new(body)
                .poll_frame(cx)
                .map_err(|never| match never {}),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            RespBody::Upstream { body, .. } => body.is_end_stream(),
            RespBody::Full(body) => body.is_end_stream(),
        }
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            RespBody::Upstream { body, .. } => body.size_hint(),
            RespBody::Full(body) => body.size_hint(),
        }
    }
}
