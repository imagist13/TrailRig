//go:build linux

package runtime

import (
	"net/netip"
	"strings"
	"testing"
)

func TestBridgeAddressAllocation(t *testing.T) {
	prefix := netip.MustParsePrefix("10.213.0.0/16")
	cases := map[uint64]string{
		1:     "10.213.0.1",
		2:     "10.213.0.2",
		255:   "10.213.0.255",
		256:   "10.213.1.0",
		65534: "10.213.255.254",
	}
	for offset, want := range cases {
		if got := addressAtOffset(prefix, offset).String(); got != want {
			t.Fatalf("addressAtOffset(%d) = %s, want %s", offset, got, want)
		}
	}
	if got := bridgeInterfaceFor(netip.MustParseAddr("10.213.0.2")); got != "trh0ad50002" {
		t.Fatalf("bridgeInterfaceFor = %q", got)
	}
}

func TestGatewayPortsAreParsedAndDeduplicated(t *testing.T) {
	ports, err := gatewayPorts(map[string]string{
		"OPENAI_BASE_URL":    "http://10.213.0.1:43123/v1",
		"ANTHROPIC_BASE_URL": "http://10.213.0.1:43123",
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(ports) != 1 || ports[0] != 43123 {
		t.Fatalf("ports = %v", ports)
	}
	if _, err = gatewayPorts(map[string]string{
		"OPENAI_BASE_URL": "http://10.213.0.1/v1",
	}); err == nil {
		t.Fatal("gateway URL without a port was accepted")
	}
}

func TestUsableResolverDropsLoopbackNameservers(t *testing.T) {
	content, ok := usableResolver([]byte(
		"# provider resolver\n" +
			"nameserver 127.0.0.53\n" +
			"nameserver 10.255.255.254\n" +
			"options edns0\n",
	))
	if !ok {
		t.Fatal("usable resolver was rejected")
	}
	text := string(content)
	if strings.Contains(text, "127.0.0.53") {
		t.Fatalf("loopback resolver retained: %q", text)
	}
	if !strings.Contains(text, "nameserver 10.255.255.254") {
		t.Fatalf("upstream resolver missing: %q", text)
	}
	if _, ok = usableResolver([]byte("nameserver 127.0.0.53\n")); ok {
		t.Fatal("loopback-only resolver was accepted")
	}
}
