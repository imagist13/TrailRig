//go:build linux

package runtime

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/netip"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
)

const (
	defaultBridgeName = "trailrig0"
	defaultBridgeCIDR = "10.213.0.0/16"
	bridgeIfaceName   = "eth0"
	bridgeLeasesFile  = "leases.json"
	bridgeLockFile    = "leases.lock"
	globalLockFile    = "global.lock"
)

type bridgeNetwork struct {
	stateDir  string
	name      string
	prefix    netip.Prefix
	gateway   netip.Addr
	logger    *slog.Logger
	mu        sync.Mutex
	ip        string
	bridge    string
	iptables  string
	sysctlSet bool
}

type bridgeLease struct {
	network *bridgeNetwork
	id      string
	address netip.Addr
	prefix  netip.Prefix
	hostIf  string
	peerIf  string
	ports   []int
	mu      sync.Mutex
	closed  bool
}

type bridgeNetworkConfig struct {
	Address   string `json:"address"`
	PrefixLen int    `json:"prefix_len"`
	Gateway   string `json:"gateway"`
	Interface string `json:"interface"`
	Peer      string `json:"peer,omitempty"`
}

type networkLeaseRecord struct {
	Address   string `json:"address"`
	Interface string `json:"interface"`
	OwnerPID  int    `json:"owner_pid"`
}

type firewallRule struct {
	table string
	args  []string
}

func newBridgeNetwork(
	stateDir string,
	name string,
	cidr string,
	logger *slog.Logger,
) (*bridgeNetwork, error) {
	if name == "" {
		name = defaultBridgeName
	}
	if cidr == "" {
		cidr = defaultBridgeCIDR
	}
	if len(name) > 15 || strings.Trim(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != "" {
		return nil, fmt.Errorf("invalid bridge interface name %q", name)
	}
	prefix, err := netip.ParsePrefix(cidr)
	if err != nil {
		return nil, fmt.Errorf("parse bridge CIDR %q: %w", cidr, err)
	}
	if !prefix.Addr().Is4() || prefix.Bits() > 30 {
		return nil, fmt.Errorf("bridge CIDR %q must be IPv4 with at least two host bits", cidr)
	}
	prefix = prefix.Masked()
	gateway := addressAtOffset(prefix, 1)
	networkDir := filepath.Join(stateDir, "network")
	if err = os.MkdirAll(networkDir, 0o700); err != nil {
		return nil, fmt.Errorf("create network state dir: %w", err)
	}
	if logger == nil {
		logger = slog.Default()
	}
	return &bridgeNetwork{
		stateDir: networkDir,
		name:     name,
		prefix:   prefix,
		gateway:  gateway,
		logger:   logger,
	}, nil
}

func (n *bridgeNetwork) acquire(env map[string]string) (*bridgeLease, error) {
	n.mu.Lock()
	err := n.ensureTools()
	n.mu.Unlock()
	if err != nil {
		return nil, err
	}
	ports, err := gatewayPorts(env)
	if err != nil {
		return nil, err
	}
	address, hostIf, err := n.allocate()
	if err != nil {
		return nil, err
	}
	return &bridgeLease{
		network: n,
		id:      fmt.Sprintf("%d-%s", os.Getpid(), address),
		address: address,
		prefix:  n.prefix,
		hostIf:  hostIf,
		peerIf:  bridgePeerInterfaceFor(address),
		ports:   ports,
	}, nil
}

func (l *bridgeLease) config() bridgeNetworkConfig {
	return bridgeNetworkConfig{
		Address:   l.address.String(),
		PrefixLen: l.prefix.Bits(),
		Gateway:   l.network.gateway.String(),
		Interface: bridgeIfaceName,
		Peer:      l.peerIf,
	}
}

// attach creates the host-side veth after the sandbox process has entered its
// network namespace, moves the peer into that namespace, and installs the
// session-specific Gateway DNAT rules.
func (l *bridgeLease) attach(pid int) error {
	return l.network.withGlobalLock(func() error {
		n := l.network
		n.mu.Lock()
		defer n.mu.Unlock()
		if err := n.ensureGlobal(); err != nil {
			return err
		}
		commands := [][]string{
			{"link", "add", l.hostIf, "type", "veth", "peer", "name", l.peerIf},
			{"link", "set", l.peerIf, "netns", strconv.Itoa(pid)},
			{"link", "set", l.hostIf, "master", n.name},
			{"link", "set", l.hostIf, "up"},
		}
		for _, args := range commands {
			if err := n.run(n.ip, args...); err != nil {
				_ = n.deleteInterface(l.hostIf)
				return err
			}
		}
		if err := n.run(n.bridge, "link", "set", "dev", l.hostIf, "isolated", "on"); err != nil {
			_ = n.deleteInterface(l.hostIf)
			return fmt.Errorf("isolate bridge port %s: %w", l.hostIf, err)
		}
		for _, rule := range l.sessionRules() {
			if err := n.ensureRule(rule); err != nil {
				_ = n.removeSessionRules(l)
				_ = n.deleteInterface(l.hostIf)
				return err
			}
		}
		return nil
	})
}

func (l *bridgeLease) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil
	}
	l.closed = true
	n := l.network
	n.mu.Lock()
	var failures []string
	if err := n.removeSessionRules(l); err != nil {
		failures = append(failures, err.Error())
	}
	if err := n.deleteInterface(l.hostIf); err != nil {
		failures = append(failures, err.Error())
	}
	n.mu.Unlock()
	if err := n.release(l.address, l.id); err != nil {
		failures = append(failures, err.Error())
	}
	if len(failures) != 0 {
		return errors.New(strings.Join(failures, "; "))
	}
	return nil
}

func (n *bridgeNetwork) ensureGlobal() error {
	if err := n.ensureTools(); err != nil {
		return err
	}
	if !n.sysctlSet {
		if err := writeSysctl("/proc/sys/net/ipv4/ip_forward", "1"); err != nil {
			return fmt.Errorf("enable IPv4 forwarding: %w", err)
		}
	}
	if _, err := os.Stat(filepath.Join("/sys/class/net", n.name)); errors.Is(err, os.ErrNotExist) {
		if err = n.run(n.ip, "link", "add", n.name, "type", "bridge"); err != nil {
			return fmt.Errorf("create bridge %s: %w", n.name, err)
		}
	} else if err != nil {
		return err
	}
	if !n.sysctlSet {
		if err := writeSysctl(
			filepath.Join("/proc/sys/net/ipv4/conf", n.name, "route_localnet"),
			"1",
		); err != nil {
			return fmt.Errorf("enable route_localnet on %s: %w", n.name, err)
		}
		n.sysctlSet = true
	}
	if err := n.run(
		n.ip,
		"addr",
		"replace",
		n.gateway.String()+"/"+strconv.Itoa(n.prefix.Bits()),
		"dev",
		n.name,
	); err != nil {
		return err
	}
	if err := n.run(n.ip, "link", "set", n.name, "up"); err != nil {
		return err
	}
	for _, rule := range n.globalRules() {
		if err := n.ensureRule(rule); err != nil {
			return err
		}
	}
	return nil
}

func (n *bridgeNetwork) ensureTools() error {
	if n.ip != "" {
		return nil
	}
	var err error
	if n.ip, err = findNetworkTool("ip"); err != nil {
		return errors.New("bridge networking requires iproute2 (ip); install it and retry")
	}
	if n.bridge, err = findNetworkTool("bridge"); err != nil {
		return errors.New("bridge port isolation requires the bridge command from iproute2")
	}
	if n.iptables, err = findNetworkTool("iptables-nft"); err != nil {
		if n.iptables, err = findNetworkTool("iptables"); err != nil {
			return errors.New("bridge NAT requires iptables-nft or iptables")
		}
	}
	return nil
}

func (n *bridgeNetwork) globalRules() []firewallRule {
	subnet := n.prefix.String()
	return []firewallRule{
		{
			table: "nat",
			args: []string{
				"POSTROUTING", "-s", subnet, "!", "-o", n.name, "-j", "MASQUERADE",
			},
		},
		{
			table: "filter",
			args: []string{
				"FORWARD", "-i", n.name, "!", "-o", n.name, "-j", "ACCEPT",
			},
		},
		{
			table: "filter",
			args: []string{
				"FORWARD", "-o", n.name, "-m", "conntrack",
				"--ctstate", "RELATED,ESTABLISHED", "-j", "ACCEPT",
			},
		},
		{
			table: "filter",
			args: []string{
				"FORWARD", "-i", n.name, "-o", n.name, "-j", "DROP",
			},
		},
	}
}

func (l *bridgeLease) sessionRules() []firewallRule {
	n := l.network
	rules := make([]firewallRule, 0, len(l.ports)*2)
	for _, port := range l.ports {
		portText := strconv.Itoa(port)
		rules = append(rules, firewallRule{
			table: "nat",
			args: []string{
				"PREROUTING", "-i", n.name, "-s", l.address.String() + "/32",
				"-d", n.gateway.String() + "/32", "-p", "tcp",
				"--dport", portText, "-j", "DNAT",
				"--to-destination", "127.0.0.1:" + portText,
			},
		})
		rules = append(rules, firewallRule{
			table: "filter",
			args: []string{
				"INPUT", "-i", n.name, "-s", l.address.String() + "/32",
				"-d", "127.0.0.1/32", "-p", "tcp",
				"--dport", portText, "-j", "ACCEPT",
			},
		})
	}
	return rules
}

func (n *bridgeNetwork) ensureRule(rule firewallRule) error {
	if n.ruleExists(rule) {
		return nil
	}
	args := []string{"-w", "5", "-A"}
	args = append(args, rule.args...)
	if err := n.run(n.iptables, append([]string{"-t", rule.table}, args...)...); err != nil {
		return fmt.Errorf("install firewall rule: %w", err)
	}
	return nil
}

func (n *bridgeNetwork) deleteInterface(name string) error {
	if !hostInterfaceExists(name) {
		return nil
	}
	if err := n.run(n.ip, "link", "del", name); err != nil &&
		!strings.Contains(err.Error(), "Cannot find device") {
		return err
	}
	return nil
}

func (n *bridgeNetwork) removeRule(rule firewallRule) error {
	if !n.ruleExists(rule) {
		return nil
	}
	args := []string{"-w", "5", "-t", rule.table, "-D"}
	args = append(args, rule.args...)
	return n.run(n.iptables, args...)
}

func (n *bridgeNetwork) ruleExists(rule firewallRule) bool {
	args := []string{"-w", "5", "-t", rule.table, "-C"}
	args = append(args, rule.args...)
	return exec.Command(n.iptables, args...).Run() == nil
}

func (n *bridgeNetwork) removeSessionRules(lease *bridgeLease) error {
	var failures []string
	for _, rule := range lease.sessionRules() {
		if err := n.removeRule(rule); err != nil {
			failures = append(failures, err.Error())
		}
	}
	if len(failures) != 0 {
		return errors.New(strings.Join(failures, "; "))
	}
	return nil
}

func (n *bridgeNetwork) run(name string, args ...string) error {
	output, err := exec.Command(name, args...).CombinedOutput()
	if err == nil {
		return nil
	}
	message := strings.TrimSpace(string(output))
	if message == "" {
		message = err.Error()
	}
	return fmt.Errorf("%s %s: %s", filepath.Base(name), strings.Join(args, " "), message)
}

func (n *bridgeNetwork) allocate() (netip.Addr, string, error) {
	var address netip.Addr
	var hostIf string
	err := n.updateLeases(func(leases map[string]networkLeaseRecord) error {
		n.cleanStaleLeases(leases)
		hostBits := 32 - n.prefix.Bits()
		limit := uint64(1) << hostBits
		for offset := uint64(2); offset < limit-1; offset++ {
			candidate := addressAtOffset(n.prefix, offset)
			if _, exists := leases[candidate.String()]; exists {
				continue
			}
			interfaceName := bridgeInterfaceFor(candidate)
			if hostInterfaceExists(interfaceName) {
				continue
			}
			address = candidate
			hostIf = interfaceName
			leases[address.String()] = networkLeaseRecord{
				Address:   address.String(),
				Interface: hostIf,
				OwnerPID:  os.Getpid(),
			}
			return nil
		}
		return fmt.Errorf("bridge address pool %s is exhausted", n.prefix)
	})
	return address, hostIf, err
}

func (n *bridgeNetwork) release(address netip.Addr, id string) error {
	return n.updateLeases(func(leases map[string]networkLeaseRecord) error {
		record, exists := leases[address.String()]
		if exists && leaseID(record) == id {
			delete(leases, address.String())
		}
		return nil
	})
}

func (n *bridgeNetwork) cleanStaleLeases(leases map[string]networkLeaseRecord) {
	for address, record := range leases {
		if processAlive(record.OwnerPID) {
			continue
		}
		delete(leases, address)
		if record.Interface != "" {
			_ = n.deleteInterface(record.Interface)
		}
	}
}

func (n *bridgeNetwork) updateLeases(
	update func(map[string]networkLeaseRecord) error,
) error {
	lock, err := os.OpenFile(
		filepath.Join(n.stateDir, bridgeLockFile),
		os.O_CREATE|os.O_RDWR,
		0o600,
	)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)

	leases := make(map[string]networkLeaseRecord)
	data, err := os.ReadFile(filepath.Join(n.stateDir, bridgeLeasesFile))
	switch {
	case err == nil:
		if len(data) != 0 {
			if err = json.Unmarshal(data, &leases); err != nil {
				return fmt.Errorf("decode bridge leases: %w", err)
			}
		}
	case errors.Is(err, os.ErrNotExist):
	default:
		return err
	}
	if err = update(leases); err != nil {
		return err
	}
	encoded, err := json.MarshalIndent(leases, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(
		filepath.Join(n.stateDir, bridgeLeasesFile),
		append(encoded, '\n'),
		0o600,
	)
}

func (n *bridgeNetwork) GC() error {
	return n.withGlobalLock(func() error {
		n.mu.Lock()
		err := n.ensureTools()
		n.mu.Unlock()
		if err != nil {
			return err
		}
		return n.updateLeases(func(leases map[string]networkLeaseRecord) error {
			n.cleanStaleLeases(leases)
			if len(leases) != 0 {
				return nil
			}
			for _, rule := range n.globalRules() {
				if err := n.removeRule(rule); err != nil {
					return err
				}
			}
			if hostInterfaceExists(n.name) {
				if err := n.run(n.ip, "link", "del", n.name); err != nil {
					return err
				}
			}
			return nil
		})
	})
}

func (n *bridgeNetwork) withGlobalLock(run func() error) error {
	lock, err := os.OpenFile(
		filepath.Join(n.stateDir, globalLockFile),
		os.O_CREATE|os.O_RDWR,
		0o600,
	)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
	return run()
}

func (n *bridgeNetwork) resolverContent() ([]byte, error) {
	candidates := []string{"/run/systemd/resolve/resolv.conf", "/etc/resolv.conf"}
	for _, path := range candidates {
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		filtered, ok := usableResolver(data)
		if ok {
			return filtered, nil
		}
	}
	return nil, errors.New(
		"cannot find a non-loopback DNS resolver; configure /etc/resolv.conf",
	)
}

func usableResolver(data []byte) ([]byte, bool) {
	var output []string
	hasNameserver := false
	scanner := bufio.NewScanner(strings.NewReader(string(data)))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "nameserver" {
			address := net.ParseIP(fields[1])
			if address == nil || address.IsLoopback() {
				continue
			}
			hasNameserver = true
			output = append(output, line)
			continue
		}
		if line != "" && !strings.HasPrefix(line, "#") {
			output = append(output, line)
		}
	}
	if !hasNameserver {
		return nil, false
	}
	return []byte(strings.Join(output, "\n") + "\n"), true
}

func gatewayPorts(env map[string]string) ([]int, error) {
	seen := make(map[int]struct{})
	for _, key := range []string{"OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"} {
		value := strings.TrimSpace(env[key])
		if value == "" {
			continue
		}
		parsed, err := url.Parse(value)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", key, err)
		}
		portText := parsed.Port()
		if portText == "" {
			return nil, fmt.Errorf("%s must include a port", key)
		}
		port, err := strconv.Atoi(portText)
		if err != nil || port < 1 || port > 65535 {
			return nil, fmt.Errorf("%s has invalid port %q", key, portText)
		}
		seen[port] = struct{}{}
	}
	ports := make([]int, 0, len(seen))
	for port := range seen {
		ports = append(ports, port)
	}
	sort.Ints(ports)
	return ports, nil
}

func addressAtOffset(prefix netip.Prefix, offset uint64) netip.Addr {
	base := prefix.Masked().Addr().As4()
	value := binary.BigEndian.Uint32(base[:])
	value += uint32(offset)
	var result [4]byte
	binary.BigEndian.PutUint32(result[:], value)
	return netip.AddrFrom4(result)
}

func bridgeInterfaceFor(address netip.Addr) string {
	bytes := address.As4()
	return fmt.Sprintf("trh%08x", binary.BigEndian.Uint32(bytes[:]))
}

func bridgePeerInterfaceFor(address netip.Addr) string {
	bytes := address.As4()
	return fmt.Sprintf("trp%08x", binary.BigEndian.Uint32(bytes[:]))
}

func leaseID(record networkLeaseRecord) string {
	return fmt.Sprintf("%d-%s", record.OwnerPID, record.Address)
}

func processAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}

func hostInterfaceExists(name string) bool {
	_, err := os.Stat(filepath.Join("/sys/class/net", name))
	return err == nil
}

func findNetworkTool(name string) (string, error) {
	if path, err := exec.LookPath(name); err == nil {
		return path, nil
	}
	for _, directory := range []string{"/usr/sbin", "/sbin", "/usr/bin", "/bin"} {
		path := filepath.Join(directory, name)
		if info, err := os.Stat(path); err == nil && !info.IsDir() {
			return path, nil
		}
	}
	return "", fmt.Errorf("%s not found", name)
}

func writeSysctl(path, value string) error {
	data, err := os.ReadFile(path)
	if err == nil && strings.TrimSpace(string(data)) == value {
		return nil
	}
	return os.WriteFile(path, []byte(value+"\n"), 0o644)
}
