//! The HTTP/1.1 client to the engines. A request and its response body drive the engine's connection from the task
//! that serves the client, so a streamed token passes from the engine's socket to the client's without waking a
//! second task, and everything that has arrived goes out in one write.

use std::collections::VecDeque;
use std::fmt;
use std::future::{poll_fn, Future};
use std::io::ErrorKind;
use std::pin::{pin, Pin};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use hyper::body::{Body, Frame, Incoming, SizeHint};
use hyper::client::conn::http1;
use hyper::header::{HeaderValue, HOST};
use hyper::{Request, Response, Uri};
use hyper_util::rt::TokioIo;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::net::TcpStream;

use crate::body::ReqBody;
use crate::MAX_BUF_SIZE;

/// Below vLLM's 5 s keep-alive: an engine that closes an idle connection as the router reuses it fails the request.
const IDLE_TIMEOUT: Duration = Duration::from_secs(3);
/// A host that is gone answers nothing, and the kernel gives up on it only after about two minutes.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const RECONNECT_INTERVAL: Duration = Duration::from_secs(1);

pub enum Error {
    /// Nothing answers at the engine's address, so it got none of the request, which comes back.
    Unreachable(std::io::Error, Box<Request<ReqBody>>),
    /// Other connect errors, such as the router's own limit on open files, say nothing about the engine.
    Connect(std::io::Error),
    Http(hyper::Error),
}

fn is_unreachable(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        ErrorKind::ConnectionRefused
            | ErrorKind::HostUnreachable
            | ErrorKind::NetworkUnreachable
            | ErrorKind::TimedOut
    )
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unreachable(e, _) | Error::Connect(e) => write!(f, "connect: {e}"),
            Error::Http(e) => e.fmt(f),
        }
    }
}

type Driver = http1::Connection<TokioIo<TcpStream>, ReqBody>;

struct Connection {
    sender: http1::SendRequest<ReqBody>,
    /// `None` once the connection has closed.
    driver: Option<Pin<Box<Driver>>>,
}

impl Connection {
    async fn open(authority: &str) -> Result<Self, Error> {
        let connect = async {
            // The name of an engine that is being replaced may not resolve.
            let addresses: Vec<_> = tokio::net::lookup_host(authority)
                .await
                .map_err(|e| std::io::Error::new(ErrorKind::HostUnreachable, e))?
                .collect();
            TcpStream::connect(&addresses[..]).await
        };
        let stream = tokio::time::timeout(CONNECT_TIMEOUT, connect)
            .await
            .unwrap_or_else(|_| Err(ErrorKind::TimedOut.into()))
            .map_err(Error::Connect)?;
        stream.set_nodelay(true).map_err(Error::Connect)?;
        let (sender, driver) = http1::Builder::new()
            .max_buf_size(MAX_BUF_SIZE)
            .handshake(TokioIo::new(stream))
            .await
            .map_err(Error::Http)?;
        Ok(Self {
            sender,
            driver: Some(Box::pin(driver)),
        })
    }

    /// Read and write what the socket allows. An error also reaches the response or its body, which report it.
    fn drive(&mut self, cx: &mut Context<'_>) {
        if let Some(driver) = &mut self.driver {
            if driver.as_mut().poll(cx).is_ready() {
                self.driver = None;
            }
        }
    }

    /// Whether the connection can take another request.
    fn reusable(&mut self) -> bool {
        self.drive(&mut Context::from_waker(Waker::noop()));
        self.driver.is_some() && self.sender.is_ready()
    }
}

/// Idle connections per engine authority, the longest idle first.
#[derive(Default)]
struct Pool {
    idle: FxHashMap<Arc<str>, VecDeque<(Instant, Connection)>>,
    reaping: bool,
}

#[derive(Clone, Default)]
pub struct Upstream {
    pool: Arc<Mutex<Pool>>,
}

/// `host:port` of an engine's URI.
fn authority(uri: &Uri) -> std::io::Result<String> {
    match uri.authority() {
        Some(a) if a.port().is_some() => Ok(a.to_string()),
        Some(a) => Ok(format!("{a}:80")),
        None => Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "no engine host",
        )),
    }
}

/// Return once the engine at `base` accepts connections.
pub async fn wait_reachable(base: &Uri) {
    let Ok(authority) = authority(base) else {
        return;
    };
    while Connection::open(&authority).await.is_err() {
        tokio::time::sleep(RECONNECT_INTERVAL).await;
    }
}

impl Upstream {
    /// Send a request to the engine its absolute URI names.
    pub async fn request(
        &self,
        mut request: Request<ReqBody>,
    ) -> Result<Response<UpstreamBody>, Error> {
        let authority: Arc<str> = authority(request.uri()).map_err(Error::Connect)?.into();
        if let Ok(host) = HeaderValue::from_str(&authority) {
            request.headers_mut().insert(HOST, host);
        }
        let path = request.uri().path_and_query().cloned();
        *request.uri_mut() = path.map_or_else(|| Uri::from_static("/"), Uri::from);
        loop {
            let (mut connection, reused) = match self.take(&authority) {
                Some(connection) => (connection, true),
                None => match Connection::open(&authority).await {
                    Err(Error::Connect(e)) if is_unreachable(&e) => {
                        return Err(Error::Unreachable(e, Box::new(request)))
                    }
                    connection => (connection?, false),
                },
            };
            let mut response = pin!(connection.sender.try_send_request(request));
            let driver = &mut connection.driver;
            let result = poll_fn(|cx| {
                if let Some(d) = driver {
                    if d.as_mut().poll(cx).is_ready() {
                        *driver = None;
                    }
                }
                response.as_mut().poll(cx)
            })
            .await;
            match result {
                Ok(response) => {
                    let (parts, body) = response.into_parts();
                    let body = UpstreamBody {
                        body,
                        connection: Some(connection),
                        authority,
                        upstream: self.clone(),
                        held: None,
                        flushed: false,
                    };
                    return Ok(Response::from_parts(parts, body));
                }
                // hyper returns the request when none of it was written: the engine had closed the idle connection.
                Err(mut e) => match e.take_message() {
                    Some(unsent) if reused => request = unsent,
                    _ => return Err(Error::Http(e.into_error())),
                },
            }
        }
    }

    fn take(&self, authority: &str) -> Option<Connection> {
        loop {
            let (since, mut connection) = self.pool.lock().idle.get_mut(authority)?.pop_back()?;
            if since.elapsed() < IDLE_TIMEOUT && connection.reusable() {
                return Some(connection);
            }
        }
    }

    fn put(&self, authority: &Arc<str>, connection: Connection) {
        let mut pool = self.pool.lock();
        pool.idle
            .entry(Arc::clone(authority))
            .or_default()
            .push_back((Instant::now(), connection));
        if !pool.reaping {
            // A body can also be dropped while the runtime shuts down, outside of it.
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                pool.reaping = true;
                runtime.spawn(self.clone().reap());
            }
        }
    }

    /// Close connections past the idle timeout until none are left.
    async fn reap(self) {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let mut expired = Vec::new();
            let mut pool = self.pool.lock();
            pool.idle.retain(|_, idle| {
                while idle
                    .front()
                    .is_some_and(|(since, _)| since.elapsed() >= IDLE_TIMEOUT)
                {
                    expired.extend(idle.pop_front());
                }
                !idle.is_empty()
            });
            if pool.idle.is_empty() {
                pool.reaping = false;
                return;
            }
        }
    }
}

/// An engine's response body. Dropped before its end, it closes the connection, which aborts the request.
pub struct UpstreamBody {
    body: Incoming,
    connection: Option<Connection>,
    authority: Arc<str>,
    upstream: Upstream,
    /// Trailers or an error, to return once the data before them is out.
    held: Option<Result<Frame<Bytes>, hyper::Error>>,
    flushed: bool,
}

impl UpstreamBody {
    /// Give the connection back once the body has been read to its end.
    fn release(&mut self) {
        if let Some(mut connection) = self.connection.take() {
            if connection.reusable() {
                self.upstream.put(&self.authority, connection);
            }
        }
    }

    /// hyper drops what it has not yet written when a body fails, and it writes when a body is pending. So an
    /// error waits for one more poll.
    fn take_held(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        if matches!(self.held, Some(Err(_))) && !self.flushed {
            self.flushed = true;
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        Poll::Ready(self.held.take())
    }
}

impl Drop for UpstreamBody {
    fn drop(&mut self) {
        // hyper does not poll a body again once its last byte is out.
        if self.body.is_end_stream() {
            self.release();
        }
    }
}

impl Body for UpstreamBody {
    type Data = Bytes;
    type Error = hyper::Error;

    /// All data that has arrived, up to the size of a read buffer, as one frame.
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        let this = self.get_mut();
        if this.held.is_some() {
            return this.take_held(cx);
        }
        let mut first: Option<Bytes> = None;
        let mut merged = BytesMut::new();
        let mut driven = false;
        loop {
            match Pin::new(&mut this.body).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => {
                    driven = false;
                    let data = match frame.into_data() {
                        Ok(data) => data,
                        Err(trailers) => {
                            this.held = Some(Ok(trailers));
                            break;
                        }
                    };
                    match &first {
                        None => first = Some(data),
                        Some(head) => {
                            if merged.is_empty() {
                                merged.extend_from_slice(head);
                            }
                            merged.extend_from_slice(&data);
                        }
                    }
                    if merged.len().max(first.as_ref().map_or(0, Bytes::len)) >= MAX_BUF_SIZE {
                        break;
                    }
                }
                Poll::Ready(Some(Err(e))) => {
                    this.held = Some(Err(e));
                    break;
                }
                Poll::Ready(None) => {
                    this.release();
                    break;
                }
                Poll::Pending if driven => {
                    if first.is_none() {
                        return Poll::Pending;
                    }
                    break;
                }
                Poll::Pending => {
                    if let Some(connection) = &mut this.connection {
                        connection.drive(cx);
                    }
                    driven = true;
                }
            }
        }
        let data = if merged.is_empty() {
            first
        } else {
            Some(merged.freeze())
        };
        match data {
            Some(data) => Poll::Ready(Some(Ok(Frame::data(data)))),
            None => this.take_held(cx),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.held.is_none() && self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}
