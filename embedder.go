package embeddings

import (
	"context"
	"fmt"
	"net/url"
	"sort"
	"strings"

	"github.com/aaronland/go-roster/v2"
)

// Embedder defines an interface for generating (vector) embeddings
type Embedder[T Float] interface {
	TextEmbeddings(context.Context, *EmbeddingsRequest) (EmbeddingsResponse[T], error)
	ImageEmbeddings(context.Context, *EmbeddingsRequest) (EmbeddingsResponse[T], error)
	Close() error
}

// EmbedderInitializationFunc is a function defined by individual embedder package and used to create
// an instance of that embedder
type EmbedderInitializationFunc[T Float] = roster.Factory[Embedder[T]]

// go-roster registries are typed so there is one per supported floating point precision.
var embedder_registry32 = roster.NewRegistry[Embedder[float32]]()
var embedder_registry64 = roster.NewRegistry[Embedder[float64]]()

func embedderRegistry[T Float]() (*roster.Registry[Embedder[T]], error) {

	var r any

	switch any(*new(T)).(type) {
	case float32:
		r = embedder_registry32
	case float64:
		r = embedder_registry64
	default:
		return nil, fmt.Errorf("Unsupported embedder type")
	}

	return r.(*roster.Registry[Embedder[T]]), nil
}

func MustRegisterEmbedder[T Float](ctx context.Context, scheme string, init_func EmbedderInitializationFunc[T]) {

	err := RegisterEmbedder(ctx, scheme, init_func)

	if err != nil {
		panic(err)
	}
}

// RegisterEmbedder registers 'scheme' as a key pointing to 'init_func' in an internal lookup table
// used to create new `Embedder` instances by the `NewEmbedder` method.
func RegisterEmbedder[T Float](ctx context.Context, scheme string, init_func EmbedderInitializationFunc[T]) error {

	r, err := embedderRegistry[T]()

	if err != nil {
		return err
	}

	return r.Register(ctx, scheme, init_func)
}

func NewEmbedder64(ctx context.Context, uri string) (Embedder[float64], error) {

	uri, err := ensureSuffix(uri, "64")

	if err != nil {
		return nil, err
	}

	return NewEmbedder[float64](ctx, uri)
}

func NewEmbedder32(ctx context.Context, uri string) (Embedder[float32], error) {

	uri, err := ensureSuffix(uri, "32")

	if err != nil {
		return nil, err
	}

	return NewEmbedder[float32](ctx, uri)
}

func ensureSuffix(uri string, suffix string) (string, error) {

	u, err := url.Parse(uri)

	if err != nil {
		return "", err
	}

	if !strings.HasSuffix(u.Scheme, suffix) {
		u.Scheme = fmt.Sprintf("%s%s", u.Scheme, suffix)
		uri = u.String()
	}

	return uri, nil
}

// newEmbedder returns a new `Embedder` instance configured by 'uri'. The value of 'uri' is parsed
// as a `url.URL` and its scheme is used as the key for a corresponding `EmbedderInitializationFunc`
// function used to instantiate the new `Embedder`. It is assumed that the scheme (and initialization
// function) have been registered by the `RegisterEmbedder` method.
func NewEmbedder[T Float](ctx context.Context, uri string) (Embedder[T], error) {

	r, err := embedderRegistry[T]()

	if err != nil {
		return nil, err
	}

	return r.New(ctx, uri)
}

// Schemes returns the list of schemes that have been registered.
func EmbedderSchemes() []string {

	ctx := context.Background()

	seen := make(map[string]bool)
	schemes := []string{}

	for _, s := range embedder_registry32.Schemes(ctx) {
		seen[s] = true
		schemes = append(schemes, s)
	}

	for _, s := range embedder_registry64.Schemes(ctx) {
		if !seen[s] {
			schemes = append(schemes, s)
		}
	}

	sort.Strings(schemes)
	return schemes
}
