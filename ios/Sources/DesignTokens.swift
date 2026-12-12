// Design tokens (colors, type, spacing, radii), light + dark. Shared meaning with go2hub/web/tokens.css.
// iOS shares meaning with web (status colors, text hierarchy, spacing, radii).
// Fonts, materials (glass) and controls stay native per Apple HIG.

import SwiftUI
import UIKit

private func dyn(_ l: (Double, Double, Double), _ d: (Double, Double, Double)) -> Color {
    Color(UIColor { $0.userInterfaceStyle == .dark
        ? UIColor(red: d.0, green: d.1, blue: d.2, alpha: 1)
        : UIColor(red: l.0, green: l.1, blue: l.2, alpha: 1) })
}

public enum DS {
    public enum ColorToken {
        public static let bgCanvas = dyn((0.9451, 0.9412, 0.9333), (0.0549, 0.0510, 0.0510))
        public static let bgSurface = dyn((1.0000, 1.0000, 1.0000), (0.0784, 0.0745, 0.0745))
        public static let bgRaised = dyn((1.0000, 1.0000, 1.0000), (0.1020, 0.0980, 0.0941))
        public static let bgSunken = dyn((0.9686, 0.9686, 0.9647), (0.1294, 0.1216, 0.1216))
        public static let bgHover = dyn((0.9451, 0.9412, 0.9333), (0.1294, 0.1216, 0.1216))
        public static let bgInverse = dyn((0.2549, 0.2431, 0.2431), (0.9451, 0.9412, 0.9333))
        public static let bgScrim = dyn((0.0549, 0.0510, 0.0510), (0.0549, 0.0510, 0.0510))
        public static let textPrimary = dyn((0.2549, 0.2431, 0.2431), (0.9451, 0.9412, 0.9333))
        public static let textSecondary = dyn((0.4078, 0.3882, 0.3725), (0.6510, 0.6353, 0.6157))
        public static let textTertiary = dyn((0.5255, 0.5059, 0.4863), (0.5255, 0.5059, 0.4863))
        public static let textOnInverse = dyn((1.0000, 1.0000, 1.0000), (0.0784, 0.0745, 0.0745))
        public static let borderHairline = dyn((0.9137, 0.9059, 0.8941), (0.1804, 0.1686, 0.1686))
        public static let borderStrong = dyn((0.7843, 0.7725, 0.7529), (0.3216, 0.3020, 0.2980))
        public static let focusRing = dyn((0.2549, 0.2431, 0.2431), (0.9451, 0.9412, 0.9333))
        public static let criticalFg = dyn((0.7608, 0.2118, 0.1216), (1.0000, 0.4902, 0.4118))
        public static let criticalBg = dyn((0.9882, 0.9333, 0.9216), (0.1686, 0.0824, 0.0667))
        public static let criticalBorder = dyn((0.9529, 0.7804, 0.7451), (0.2902, 0.1255, 0.0980))
        public static let warningFg = dyn((0.6196, 0.3529, 0.0235), (0.9412, 0.6902, 0.2902))
        public static let warningBg = dyn((0.9843, 0.9490, 0.8863), (0.1647, 0.1216, 0.0549))
        public static let warningBorder = dyn((0.9373, 0.8353, 0.6510), (0.2902, 0.2118, 0.0745))
        public static let successFg = dyn((0.1725, 0.4784, 0.2667), (0.4235, 0.7961, 0.5451))
        public static let successBg = dyn((0.9176, 0.9608, 0.9294), (0.0627, 0.1412, 0.1020))
        public static let successBorder = dyn((0.7608, 0.8824, 0.7961), (0.1137, 0.2510, 0.1608))
        public static let textOnScrim = dyn((1.0000, 1.0000, 1.0000), (1.0000, 1.0000, 1.0000))
        public static let thermal0 = dyn((0.0431, 0.0392, 0.1176), (0.0431, 0.0392, 0.1176))
        public static let thermal1 = dyn((0.2314, 0.0588, 0.4392), (0.2314, 0.0588, 0.4392))
        public static let thermal2 = dyn((0.5490, 0.1608, 0.5059), (0.5490, 0.1608, 0.5059))
        public static let thermal3 = dyn((0.8706, 0.2863, 0.4078), (0.8706, 0.2863, 0.4078))
        public static let thermal4 = dyn((0.9686, 0.5255, 0.2314), (0.9686, 0.5255, 0.2314))
        public static let thermal5 = dyn((0.9922, 0.8314, 0.2353), (0.9922, 0.8314, 0.2353))
        public static let thermal6 = dyn((1.0000, 0.9843, 0.9020), (1.0000, 0.9843, 0.9020))
        public static let thermalMark = dyn((0.3686, 0.9020, 0.8784), (0.3686, 0.9020, 0.8784))
    }
    public enum Space {
        public static let s1: CGFloat = 4
        public static let s2: CGFloat = 8
        public static let s3: CGFloat = 12
        public static let s4: CGFloat = 16
        public static let s5: CGFloat = 20
        public static let s6: CGFloat = 24
        public static let s8: CGFloat = 32
        public static let s10: CGFloat = 40
        public static let s12: CGFloat = 48
        public static let s16: CGFloat = 64
    }
    public enum Radius {
        public static let xs: CGFloat = 6
        public static let sm: CGFloat = 10
        public static let md: CGFloat = 14
        public static let lg: CGFloat = 20
        public static let xl: CGFloat = 28
        public static let pill: CGFloat = 999
    }
    public enum Layout {
        public static let insetGap: CGFloat = 8
        public static let sidebarWidth: CGFloat = 248
        public static let contentPadMobile: CGFloat = 16
        public static let contentPadDesktop: CGFloat = 32
        public static let readingWidth: CGFloat = 720
        public static let pageWidth: CGFloat = 1120
        public static let touchTarget: CGFloat = 44
        public static let tabbarHeight: CGFloat = 64
        public static let cardInset: CGFloat = 16
        public static let cardGap: CGFloat = 12
        public static let cardLineGap: CGFloat = 4
    }
    public enum Motion {
        public static let fast: Double = 0.12
        public static let base: Double = 0.2
        public static let slow: Double = 0.32
    }
}
