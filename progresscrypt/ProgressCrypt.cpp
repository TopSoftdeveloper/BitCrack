#include "ProgressCrypt.h"

#include <stdint.h>
#include <string.h>

#include <fstream>
#include <random>
#include <vector>

// Shared by cuBitCrack and the Windows verifier. Knowing the file is not enough
// to read the cursors or to rebuild a valid hash.
static const uint8_t kProgressKey[32] = {
	0x6d, 0x1a, 0xc4, 0x93, 0x27, 0xe8, 0x5b, 0x04,
	0xb7, 0x62, 0x9f, 0x11, 0xd0, 0x48, 0xae, 0x73,
	0x15, 0x8c, 0xf2, 0x66, 0x3a, 0x91, 0xde, 0x0b,
	0x54, 0xc7, 0x29, 0x80, 0xef, 0x3d, 0x76, 0xa2
};

static uint32_t rotr(uint32_t x, uint32_t n)
{
	return (x >> n) | (x << (32 - n));
}

static uint32_t loadBe32(const uint8_t *p)
{
	return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void storeBe32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v >> 24);
	p[1] = (uint8_t)(v >> 16);
	p[2] = (uint8_t)(v >> 8);
	p[3] = (uint8_t)v;
}

static const uint32_t K[64] = {
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

static void sha256Block(uint32_t state[8], const uint8_t block[64])
{
	uint32_t w[64];
	for(int i = 0; i < 16; i++) {
		w[i] = loadBe32(block + (i * 4));
	}
	for(int i = 16; i < 64; i++) {
		uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
		uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
		w[i] = w[i - 16] + s0 + w[i - 7] + s1;
	}

	uint32_t a = state[0];
	uint32_t b = state[1];
	uint32_t c = state[2];
	uint32_t d = state[3];
	uint32_t e = state[4];
	uint32_t f = state[5];
	uint32_t g = state[6];
	uint32_t h = state[7];

	for(int i = 0; i < 64; i++) {
		uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
		uint32_t ch = (e & f) ^ ((~e) & g);
		uint32_t t1 = h + S1 + ch + K[i] + w[i];
		uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
		uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
		uint32_t t2 = S0 + maj;
		h = g;
		g = f;
		f = e;
		e = d + t1;
		d = c;
		c = b;
		b = a;
		a = t1 + t2;
	}

	state[0] += a;
	state[1] += b;
	state[2] += c;
	state[3] += d;
	state[4] += e;
	state[5] += f;
	state[6] += g;
	state[7] += h;
}

static void sha256(const uint8_t *data, size_t len, uint8_t out[32])
{
	uint32_t state[8] = {
		0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
		0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
	};

	uint8_t block[64];
	size_t off = 0;
	while(len - off >= 64) {
		sha256Block(state, data + off);
		off += 64;
	}

	size_t rem = len - off;
	memset(block, 0, sizeof(block));
	if(rem > 0) {
		memcpy(block, data + off, rem);
	}
	block[rem] = 0x80;

	if(rem >= 56) {
		sha256Block(state, block);
		memset(block, 0, sizeof(block));
	}

	uint64_t bits = (uint64_t)len * 8;
	for(int i = 0; i < 8; i++) {
		block[63 - i] = (uint8_t)(bits >> (8 * i));
	}
	sha256Block(state, block);

	for(int i = 0; i < 8; i++) {
		storeBe32(out + (i * 4), state[i]);
	}
}

static void hmacSha256(const uint8_t *key, size_t keyLen, const uint8_t *data, size_t dataLen, uint8_t out[32])
{
	uint8_t keyBlock[64];
	memset(keyBlock, 0, sizeof(keyBlock));

	if(keyLen > 64) {
		sha256(key, keyLen, keyBlock);
	} else if(keyLen > 0) {
		memcpy(keyBlock, key, keyLen);
	}

	uint8_t ipad[64];
	uint8_t opad[64];
	for(int i = 0; i < 64; i++) {
		ipad[i] = (uint8_t)(keyBlock[i] ^ 0x36);
		opad[i] = (uint8_t)(keyBlock[i] ^ 0x5c);
	}

	std::vector<uint8_t> inner(64 + dataLen);
	memcpy(&inner[0], ipad, 64);
	if(dataLen > 0) {
		memcpy(&inner[64], data, dataLen);
	}
	uint8_t innerHash[32];
	sha256(&inner[0], inner.size(), innerHash);

	uint8_t outer[64 + 32];
	memcpy(outer, opad, 64);
	memcpy(outer + 64, innerHash, 32);
	sha256(outer, sizeof(outer), out);
}

static int hexValue(char c)
{
	if(c >= '0' && c <= '9') {
		return c - '0';
	}
	if(c >= 'a' && c <= 'f') {
		return c - 'a' + 10;
	}
	if(c >= 'A' && c <= 'F') {
		return c - 'A' + 10;
	}
	return -1;
}

static std::string toHex(const uint8_t *data, size_t len)
{
	static const char *digits = "0123456789abcdef";
	std::string out;
	out.resize(len * 2);
	for(size_t i = 0; i < len; i++) {
		out[i * 2] = digits[data[i] >> 4];
		out[i * 2 + 1] = digits[data[i] & 0x0f];
	}
	return out;
}

static bool fromHex(const std::string &hex, std::vector<uint8_t> &out)
{
	if((hex.size() % 2) != 0) {
		return false;
	}
	out.clear();
	out.reserve(hex.size() / 2);
	for(size_t i = 0; i < hex.size(); i += 2) {
		int hi = hexValue(hex[i]);
		int lo = hexValue(hex[i + 1]);
		if(hi < 0 || lo < 0) {
			return false;
		}
		out.push_back((uint8_t)((hi << 4) | lo));
	}
	return true;
}

static std::string lowerCopy(const std::string &s)
{
	std::string out = s;
	for(size_t i = 0; i < out.size(); i++) {
		unsigned char c = (unsigned char)out[i];
		if(c >= 'A' && c <= 'Z') {
			out[i] = (char)(c - 'A' + 'a');
		}
	}
	return out;
}

static std::string trimSpaces(const std::string &s)
{
	size_t left = 0;
	while(left < s.size() && s[left] == ' ') {
		left++;
	}
	size_t right = s.size();
	while(right > left && s[right - 1] == ' ') {
		right--;
	}
	return s.substr(left, right - left);
}

static bool allDigits(const std::string &s)
{
	if(s.empty()) {
		return false;
	}
	for(size_t i = 0; i < s.size(); i++) {
		if(s[i] < '0' || s[i] > '9') {
			return false;
		}
	}
	return true;
}

static bool prefixedId(const std::string &key, const char *prefix)
{
	size_t n = strlen(prefix);
	if(key.size() <= n || key.compare(0, n, prefix) != 0) {
		return false;
	}
	std::string rest = key.substr(n);
	if(!rest.empty() && rest[0] == '.') {
		rest = rest.substr(1);
	}
	return allDigits(rest);
}

bool progressIsSecretField(const std::string &key)
{
	if(key == "start" || key == "next" || key == "end") {
		return true;
	}
	return prefixedId(key, "next") || prefixedId(key, "end") || prefixedId(key, "queue");
}

static void keystreamXor(const uint8_t iv[16], const uint8_t *in, uint8_t *out, size_t len)
{
	uint32_t counter = 0;
	size_t off = 0;
	while(off < len) {
		uint8_t block[20];
		memcpy(block, iv, 16);
		storeBe32(block + 16, counter);

		uint8_t stream[32];
		hmacSha256(kProgressKey, sizeof(kProgressKey), block, sizeof(block), stream);

		size_t n = len - off;
		if(n > sizeof(stream)) {
			n = sizeof(stream);
		}
		for(size_t i = 0; i < n; i++) {
			out[off + i] = (uint8_t)(in[off + i] ^ stream[i]);
		}
		counter++;
		off += n;
	}
}

static bool randomBytes(uint8_t *buf, size_t len)
{
	try {
		std::random_device dev;
		size_t off = 0;
		while(off < len) {
			unsigned int r = dev();
			size_t n = len - off;
			if(n > sizeof(r)) {
				n = sizeof(r);
			}
			memcpy(buf + off, &r, n);
			off += n;
		}
		return true;
	} catch(...) {
		return false;
	}
}

std::string progressEncrypt(const std::string &plain)
{
	uint8_t iv[16];
	if(!randomBytes(iv, sizeof(iv))) {
		return "";
	}

	std::vector<uint8_t> cipher(plain.size());
	if(!plain.empty()) {
		keystreamXor(iv, (const uint8_t *)plain.data(), &cipher[0], plain.size());
	}

	std::vector<uint8_t> packed(16 + cipher.size());
	memcpy(&packed[0], iv, 16);
	if(!cipher.empty()) {
		memcpy(&packed[16], &cipher[0], cipher.size());
	}
	return "enc1:" + toHex(&packed[0], packed.size());
}

bool progressDecrypt(const std::string &stored, std::string &plain)
{
	plain.clear();
	if(stored.size() < 5 || stored.compare(0, 5, "enc1:") != 0) {
		return false;
	}

	std::vector<uint8_t> packed;
	if(!fromHex(stored.substr(5), packed) || packed.size() < 16) {
		return false;
	}

	uint8_t iv[16];
	memcpy(iv, &packed[0], 16);
	size_t n = packed.size() - 16;
	std::vector<uint8_t> out(n);
	if(n > 0) {
		keystreamXor(iv, &packed[16], &out[0], n);
		plain.assign((const char *)&out[0], n);
	}
	return true;
}

std::string progressFileHash(const std::map<std::string, std::string> &fields)
{
	std::string msg;
	for(std::map<std::string, std::string>::const_iterator it = fields.begin(); it != fields.end(); ++it) {
		if(it->first == "hash") {
			continue;
		}
		msg += it->first;
		msg += "=";
		msg += it->second;
		msg += "\n";
	}

	uint8_t mac[32];
	hmacSha256(kProgressKey, sizeof(kProgressKey), (const uint8_t *)msg.data(), msg.size(), mac);
	return toHex(mac, sizeof(mac));
}

bool progressHashMatches(const std::map<std::string, std::string> &fields, const std::string &hashHex)
{
	std::string expect = progressFileHash(fields);
	return lowerCopy(expect) == lowerCopy(hashHex);
}

bool progressLoadFile(const std::string &path, std::map<std::string, std::string> &fields, std::string &err)
{
	fields.clear();
	std::ifstream in(path.c_str());
	if(!in.is_open()) {
		err = "cannot open '" + path + "'";
		return false;
	}

	std::string line;
	int lineNo = 0;
	while(std::getline(in, line)) {
		lineNo++;
		if(!line.empty() && line[line.size() - 1] == '\r') {
			line.erase(line.size() - 1);
		}
		if(trimSpaces(line).empty()) {
			continue;
		}

		size_t eq = line.find('=');
		if(eq == std::string::npos) {
			err = "invalid line " + std::to_string(lineNo);
			return false;
		}

		std::string key = lowerCopy(trimSpaces(line.substr(0, eq)));
		std::string value = trimSpaces(line.substr(eq + 1));
		if(key.empty()) {
			err = "missing key on line " + std::to_string(lineNo);
			return false;
		}
		fields[key] = value;
	}

	return true;
}
