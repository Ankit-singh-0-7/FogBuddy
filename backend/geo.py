B32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def decode(gh):
    lat = [-90.0, 90.0]
    lon = [-180.0, 180.0]
    even = True
    for c in gh:
        cd = B32.index(c)
        for mask in (16, 8, 4, 2, 1):
            rng = lon if even else lat
            mid = (rng[0] + rng[1]) / 2
            if cd & mask:
                rng[0] = mid
            else:
                rng[1] = mid
            even = not even
    return (lat[0] + lat[1]) / 2, (lon[0] + lon[1]) / 2, lat[1] - lat[0], lon[1] - lon[0]


def encode(lat, lon, prec=6):
    lat_r = [-90.0, 90.0]
    lon_r = [-180.0, 180.0]
    bits = (16, 8, 4, 2, 1)
    bit = 0
    ch = 0
    even = True
    out = ""
    while len(out) < prec:
        rng, val = (lon_r, lon) if even else (lat_r, lat)
        mid = (rng[0] + rng[1]) / 2
        if val > mid:
            ch |= bits[bit]
            rng[0] = mid
        else:
            rng[1] = mid
        even = not even
        if bit < 4:
            bit += 1
        else:
            out += B32[ch]
            bit = 0
            ch = 0
    return out


def neighbors(gh, radius=1):
    lat, lon, dlat, dlon = decode(gh)
    out = set()
    for i in range(-radius, radius + 1):
        for j in range(-radius, radius + 1):
            la = max(-89.999, min(89.999, lat + i * dlat))
            lo = ((lon + j * dlon + 180) % 360) - 180
            out.add(encode(la, lo, len(gh)))
    return out
